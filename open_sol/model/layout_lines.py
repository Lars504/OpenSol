"""Line parameters straight from a chip layout: a vertical cut through a layout and its process stack as a 2D
cross-section model, the metal in it as terminals and grounds of electric_currents_ac with a line_parameters feature.
In memory; api.layout_lines_model reads the files."""
# The cut runs from start to end in layout coordinates, at any angle; the model's x is the distance from start and its y
# the stack height above the bottom of the window. The lines are taken to run perpendicular to the cut: a cut that
# crosses them at an angle shows them too wide.
# Sections are exact: the mask of an entry is offset at its bottom and top (process_stack.edge_growth) and cut there,
# each piece of a tilted wall is the trapezoid between. An entry with `steps` gives its staircase. An entry with `blur`
# is cut through its printed outline (process_stack; before bias and walls), so a line shows its printed width:
# within 1e-5 of the blur along straight lines, 1/50 at round corners. A mask that does not survive the blur gives a
# note.
# Metal pieces that touch are one conductor (a via between two layers), named after its largest piece: the stack entry,
# numbered along the cut when the entry shows several conductors.
import math
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from .definition_helpers import spec_merged_materials
from .layout_import import _unique
from .polygon_booleans import boolean, box_ring, loops
from .polygon_offset import offset_region
from .process_stack import (LENGTH_UNITS, UNLISTED_CHOICES, _decimal, _masked_entries, _paint, _priority_notes,
                            edge_growth, height_window)
from .spec import (OUTER_FACES, DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, RefinementSpec,
                   RESERVED_ENTITY_NAMES, StudySpec)

METAL = 1e5                  # [S/m]: materials from here on are conductors of the line model
CELLS_ACROSS = 4             # of the thinner side of a metal piece (default mesh)
CELLS_ALONG = 25             # of the longer side of the window (default mesh)
_SAME = 1e-9                 # relative to the length of the cut


@dataclass(eq=False)
class SectionPiece:
    """A connected piece of one stack entry in the section: object = its geometry object; z0 < z1 and the x intervals
    there [m], in model coordinates before the window cuts them."""
    object: str
    entry: str
    z0: float
    z1: float
    bottom: tuple
    top: tuple

    def interval(self, z) -> tuple:
        share = (z - self.z0) / (self.z1 - self.z0)
        return tuple(low + share * (high - low) for low, high in zip(self.bottom, self.top))

    @property
    def area(self) -> float:
        return 0.5 * (self.z1 - self.z0) * (self.bottom[1] - self.bottom[0] + self.top[1] - self.top[0])

    def touches(self, other, tolerance) -> bool:
        low, high = max(self.z0, other.z0), min(self.z1, other.z1)
        if low > high + tolerance:
            return False
        for z in (low, high):
            (a, b), (c, d) = self.interval(z), other.interval(z)
            if a <= d + tolerance and c <= b + tolerance:
                return True
        return False


@dataclass(frozen=True, eq=False)
class LayoutLines:
    """spec (check, save or run it like any other model); conductors [{name, role 'line' / 'ground' / 'floating',
    layers, objects, x0, x1, y0, y1 [m]}] in the order along the cut; layers (one record per stack entry, as
    process_stack_model's); notes."""
    spec: ModelSpec
    conductors: tuple
    layers: tuple
    notes: tuple


# ---- the section ----
def _crossings(rings, length) -> list:
    """Intervals (x0, x1) of the line y = 0 inside a region (even-odd), those on 0 < x < length."""
    values = []
    for ring in rings:
        following = np.roll(ring, -1, axis=0)
        crossed = (ring[:, 1] <= 0.0) != (following[:, 1] <= 0.0)
        a, b = ring[crossed], following[crossed]
        values.append(a[:, 0] - a[:, 1] * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
    values = np.sort(np.concatenate(values)) if values else np.empty(0)
    return [(low, high) for low, high in values.reshape(-1, 2).tolist()
            if high - low > _SAME * length and high > 0.0 and low < length]


def _pieces(item, unit, start, turn, length) -> list:
    """[(z0, z1, bottom interval, top interval)] of an entry with a mask on the cut from start, `turn` rotating row
    vectors onto it. Regions are offset in layout coordinates: a turned outline has almost axis-parallel edges, which
    the polygon booleans do not take."""
    entry, height, growth = item.entry, item.z1 - item.z0, edge_growth(item, unit)
    rings = item.rings
    if item.outside:   # the layer less its shapes, with edges of its own only far from the cut
        corners = np.concatenate([*rings, start[None], start[None] + length * turn[:, 0][None]])
        low, high = corners.min(axis=0), corners.max(axis=0)
        reach = float(np.max(high - low)) + 2.0 * (abs(growth(0.0)) + abs(growth(height)))
        rings = loops(boolean([[box_ring(*(low - reach), *(high + reach))]], [rings]))

    def section(t):
        try:
            return _crossings([(ring - start) @ turn for ring in offset_region(rings, growth(t))], length)
        except ValueError as error:
            raise ValueError(f"stack layer '{entry.name}': {error}") from error
    if entry.steps is not None and entry.sidewall_angle:
        edges = np.linspace(item.z0, item.z1, entry.steps + 1).tolist()
        return [(edges[k], edges[k + 1], piece, piece) for k in range(entry.steps)
                for piece in section((k + 0.5) / entry.steps * height)]
    bottom = section(0.0)
    if not entry.sidewall_angle:
        return [(item.z0, item.z1, piece, piece) for piece in bottom]
    middle, top = section(0.5 * height), section(height)
    straight = len(bottom) == len(middle) == len(top) and all(
        abs(0.5 * (low + high) - centre) <= 1e3 * _SAME * length
        for below, between, above in zip(bottom, middle, top) for low, centre, high in zip(below, between, above))
    if not straight:
        raise ValueError(f"stack layer '{entry.name}': its walls tilted by {entry.sidewall_angle:g} deg close a detail "
                         "or pass a corner at the cut: move the cut or give the layer 'steps' (e.g. 10)")
    return [(item.z0, item.z1, below, above) for below, above in zip(bottom, top)]


def _clipped(points, size) -> list:
    """Convex polygon cut to the window [0, size x] x [0, size y]."""
    for axis, sign, bound in ((0, 1.0, 0.0), (0, -1.0, -size[0]), (1, 1.0, 0.0), (1, -1.0, -size[1])):
        kept = []
        for k, point in enumerate(points):
            previous = points[k - 1]
            depth, before = sign * point[axis] - bound, sign * previous[axis] - bound
            if (depth >= 0.0) != (before >= 0.0):
                share = before / (before - depth)
                crossing = [previous[i] + share * (point[i] - previous[i]) for i in range(2)]
                crossing[axis] = sign * bound + 0.0
                kept.append(tuple(crossing))
            if depth >= 0.0:
                kept.append(point)
        points = [point for k, point in enumerate(kept) if point != kept[k - 1]]
        if len(points) < 3:
            return []
    return points


def _shape(name, piece, size) -> GeometrySpec | None:
    """The geometry object of a piece inside the window, None without one."""
    z0, z1, (a, b), (c, d) = piece
    points = _clipped([(a, z0), (b, z0), (d, z1), (c, z1)], size)
    if not points:
        return None
    if a == c and b == d:
        (x0, x1), (y0, y1) = ((min(values), max(values)) for values in zip(*points))
        return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})
    return GeometrySpec(name, 'polygon', {'points': [list(point) for point in points]})


def stack_section(layout, stack, start, end, margin=None, unlisted='warn', title='Layout cross-section') -> tuple:
    """(2D ModelSpec without physics, [SectionPiece] of the entries with a mask and the films, records, notes) of the
    vertical cut from start to end [m] (layout coordinates) through a Layout built with a ProcessStack. margin [m]:
    height added above and below where the stack has no z_window (default a tenth of the cut's length)."""
    stack.check()
    if unlisted not in UNLISTED_CHOICES:
        raise ValueError(f"unlisted must be one of {', '.join(UNLISTED_CHOICES)}, got {unlisted!r}")
    start, end = (np.asarray(point, dtype=np.float64) for point in (start, end))
    if start.shape != (2,) or end.shape != (2,) or not (np.isfinite(start).all() and np.isfinite(end).all()):
        raise ValueError('the cut needs start and end as (x, y) [m] of the layout')
    length = float(np.hypot(*(end - start)))
    if not length > 0.0:
        raise ValueError('the cut has no length: start and end coincide')
    along = (end - start) / length
    turn = np.array([[along[0], -along[1]], [along[1], along[0]]])      # row vectors: the cut onto the x axis
    notes = list(layout.notes)
    unit = Decimal(LENGTH_UNITS[stack.length_unit])
    imported = _masked_entries(layout, stack, float(unit), unlisted, notes)
    bottom, top = height_window(stack, imported, 0.1 * length if margin is None else float(margin), unit)
    size = (length, float(top - bottom))
    spec = ModelSpec(title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]))
    spec.description = (f"Vertical cut through a layout with the process stack '{stack.title or 'untitled'}', from "
                        f'({start[0]:g}, {start[1]:g}) m to ({end[0]:g}, {end[1]:g}) m: x is the distance along the '
                        f'cut, y = 0 lies at the stack height {float(bottom):g} m.')
    taken = set(RESERVED_ENTITY_NAMES)
    pieces, built, objects = [], [], []
    for item in imported:
        entry = item.entry
        item.z0 = float(_decimal(entry.z) * unit - bottom)
        item.z1 = float((_decimal(entry.z) + _decimal(entry.thickness)) * unit - bottom)
        if item.film:
            found = [(item.z0, item.z1, (0.0, length), (0.0, length))]
        else:
            found = _pieces(item, float(unit), start, turn, length)
        names = []
        for piece in found:
            name = _unique(entry.name, taken)
            shape = _shape(name, piece, size)
            if shape is None:
                taken.discard(name)
                continue
            spec.geometry.append(shape)
            names.append(name)
            pieces.append(SectionPiece(name, entry.name, *piece))
            item.region.append(np.array(_clipped([(piece[2][0], piece[0]), (piece[2][1], piece[0]),
                                                  (piece[3][1], piece[1]), (piece[3][0], piece[1])], size)))
        if not names:
            notes.append(f"stack layer '{entry.name}' does not reach the cut: not built")
            continue
        built.append(item)
        objects.append(names)
    if not built:
        raise ValueError('the cut meets no layer of the process stack')
    notes += _priority_notes(built)
    materials = _paint(spec, stack, built, objects, notes)
    if stack.background is not None:
        material = stack.material_spec(stack.background)
        material.name = _unique('background', {item.name for item in spec.materials})
        material.selection = ['all']
        spec.materials.insert(0, material)
    records = [{'layer': item.entry.name, 'mask': item.entry.mask, 'material': name, 'objects': len(names),
                'z0': item.z0, 'z1': item.z1, 'sidewall_angle': float(item.entry.sidewall_angle)}
               for item, name, names in zip(built, materials, objects)]
    return spec, pieces, records, notes


# ---- the conductors ----
def _conductors(spec, pieces) -> list:
    """[[SectionPiece]] of the metal pieces, those that touch together, along the cut."""
    conductivity = {}
    for material, properties, _ in spec_merged_materials(spec):
        value = (properties or {}).get('sigma_dc')
        if value is not None and not isinstance(value, (int, float)):
            raise ValueError(f"material '{material.name}': sigma_dc must be a number to find the conductors, got "
                             f'{value!r}')
        for name in material.selection:
            conductivity[name] = value or 0.0
    metal = [piece for piece in pieces if conductivity.get(piece.object, 0.0) >= METAL]
    groups, tolerance = [], _SAME * float(spec.domain.size_x)
    for piece in metal:
        joined = [group for group in groups if any(piece.touches(other, tolerance) for other in group)]
        groups = [group for group in groups if group not in joined] + [sum(joined, []) + [piece]]
    for group in groups:
        if len({conductivity[piece.object] for piece in group}) > 1:
            raise ValueError(f"the stack layers {', '.join(sorted({piece.entry for piece in group}))} touch at the cut "
                             'and have different conductivities: one conductor needs one conductivity')
    return sorted(groups, key=lambda group: min(piece.bottom[0] for piece in group))


def _named(groups) -> dict:
    """{conductor name: pieces}: the entry of the largest piece, numbered where several share it."""
    leading = [max(group, key=lambda piece: piece.area).entry for group in groups]
    counts, named = dict.fromkeys(leading, 0), {}
    for entry, group in zip(leading, groups):
        counts[entry] += 1
        name = entry if leading.count(entry) == 1 else f'{entry}_{counts[entry]}'
        if name in named:
            raise ValueError(f"two conductors would be named '{name}': rename a stack layer")
        named[name] = group
    return named


def _chosen(wanted, named, what) -> list:
    """Conductor names of names given as conductors or stack entries (every conductor with a piece of it)."""
    names = []
    for name in (wanted,) if isinstance(wanted, str) else wanted:
        found = [name] if name in named else [key for key, group in named.items()
                                              if any(piece.entry == name for piece in group)]
        if not found:
            raise ValueError(f"{what} '{name}' is no conductor of the cross-section; there are "
                             f"{', '.join(named) or 'none'}")
        names += [key for key in found if key not in names]
    return names


def _default_mesh(spec, metal) -> MeshSpec:
    """Triangles fine in every metal piece, growing to a coarse size far from it."""
    refinements = [RefinementSpec(piece.object, min(piece.z1 - piece.z0, piece.area / (piece.z1 - piece.z0))
                                  / CELLS_ACROSS) for piece in metal]
    return MeshSpec(name='section', kind='triangles', mode='nonuniform',
                    dx=max(spec.domain.size_x, spec.domain.size_y) / CELLS_ALONG, max_ratio=1.3,
                    refinements=refinements)


def lines_model(layout, stack, start, end, ground, floating=(), margin=None, mesh=None, unlisted='warn',
                title='Line parameters of a layout', **line) -> LayoutLines:
    """The line_parameters model of a cut through an in-memory Layout with a ProcessStack (stack_section). ground: the
    return conductor, names of conductors, of stack layers (all their conductors in the cut) or of window sides ('x_lo',
    'x_hi', 'y_lo', 'y_hi': a perfect conductor there); floating: conductors without a connection; every other metal
    piece is a line. mesh: a MeshSpec of triangles or the element size in the metal [m] (default a quarter of the
    thinner side of each piece). line: parameters of the line_parameters feature (frequency_start, frequency_stop,
    line_length, export, ...). ValueError for whatever does not fit."""
    spec, pieces, records, notes = stack_section(layout, stack, start, end, margin, unlisted, title)
    named = _named(_conductors(spec, pieces))
    ground = (ground,) if isinstance(ground, str) else tuple(ground)
    sides = [name for name in ground if name in OUTER_FACES]
    grounded = _chosen([name for name in ground if name not in sides], named, 'ground')
    isolated = _chosen(floating, named, 'floating conductor')
    if set(grounded) & set(isolated):
        raise ValueError(f"'{min(set(grounded) & set(isolated))}' cannot be grounded and floating")
    if not ground:
        raise ValueError(f"name the ground, the return conductor: of {', '.join(named) or 'no conductors'} or a side "
                         'of the window')
    roles = {name: 'ground' if name in grounded else 'floating' if name in isolated else 'line' for name in named}
    if 'line' not in roles.values():
        raise ValueError('the cut meets no metal that is not grounded or floating: there is no line')
    features = [FeatureSpec('ground_sides', 'ground', sides)] if sides else []
    for name, group in named.items():
        kind = 'ground' if roles[name] == 'ground' else 'terminal'
        params = {} if kind == 'ground' else {'drive': 'floating'} if roles[name] == 'floating' else {
            'drive': 'voltage', 'voltage': 1.0}
        features.append(FeatureSpec(name, kind, [piece.object for piece in group], params))
    if 'line_parameters' in {feature.name for feature in features}:
        raise ValueError("a stack layer is named 'line_parameters', as the feature: rename it")
    features.append(FeatureSpec('line_parameters', 'line_parameters', [], dict(line)))
    frequency = line.get('frequency_stop', 1e10)
    spec.physics = [PhysicsSpec('currents', 'electric_currents_ac', settings={
        'frequency': frequency, 'discretization': 'quadratic'}, features=features)]
    metal = [piece for group in named.values() for piece in group]
    if isinstance(mesh, MeshSpec):
        spec.meshes = [mesh]
    else:
        spec.meshes = [_default_mesh(spec, metal)]
        if mesh is not None:
            if not (math.isfinite(float(mesh)) and float(mesh) > 0.0):
                raise ValueError(f'mesh must be a MeshSpec or an element size > 0 [m], got {mesh!r}')
            for refinement in spec.meshes[0].refinements:
                refinement.dx = float(mesh)
    spec.study = StudySpec(type='stationary')
    conductors = tuple({
        'name': name, 'role': roles[name], 'layers': sorted({piece.entry for piece in group}),
        'objects': [piece.object for piece in group],
        'x0': max(0.0, min(min(piece.bottom[0], piece.top[0]) for piece in group)),
        'x1': min(float(spec.domain.size_x), max(max(piece.bottom[1], piece.top[1]) for piece in group)),
        'y0': min(piece.z0 for piece in group), 'y1': max(piece.z1 for piece in group)}
        for name, group in named.items())
    return LayoutLines(spec, conductors, tuple(records), tuple(notes))
