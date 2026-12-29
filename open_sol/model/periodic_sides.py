"""Check of periodic models (validation; CPU, numpy, no mesh): what lies along one side of a periodic / Bloch pair must
continue on the other. side_mismatch compares the two sides of a PeriodicCondition through its SymmetryMap (translation,
rotation or a translation with a shift along the side: shifted pairs); periodic_side_issues calls it for every periodic
axis of the settings, the periodic faces and the periodic_condition features. Not checked: CAD solids at a side, 1D and
polar / spherical domains, material expressions of x / y."""
# Samples lie on the side inside the boxes of the primitives that reach it, on both sides of the pair, taken just inside
# the window. A primitive is CUT at a sample when it also holds the point just outside, unless it ends in a flat face a
# little further out (an edge extension: a layer drawn past the edge). A difference where a primitive is cut and does
# not hold the image is a missing copy. A difference of objects that end at the side is what a layered cell or a free
# surface looks like: reported only where the build refuses it (needs_source: hi-side unknowns without a lo-side
# partner; gmsh tetrahedra: outlines on the face without an image).
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..fem.mesh import wrapped_shift
from ..fem.periodic_constraints import SymmetryMap
from .definition_helpers import mesh_kind_of
from .definition_periodic import PeriodicCondition, _cut_plane, _extents, spec_window, validation_conditions
from .geometry import (CAD_KIND, GEOMETRY_KINDS, axis_parallel_faces, composite_inputs, contains_points_3d,
                       expand_entities, material_paint_order, material_selections, tagged_objects)
from .schema import Issue, known_physics

SIDE_SAMPLES = 1 << 17          # samples per side at most, shared by the primitives reaching the pair
_SAMPLES = {2: 1024, 3: 48}     # samples per direction in a primitive's box, by dimension (fewer with many primitives)
_FEWEST = {2: 64, 3: 12}
_SAMPLE_SHIFT = 0.5 * (math.sqrt(5.0) - 1.0)   # position inside each interval: off the edges of drawn shapes
_BOX_MARGIN = 0.05              # the sampled box reaches this share past the primitive's: its outline is seen
EXTENSION_FRACTION = 0.25       # a flat end beyond the side by at most this share of the reach inside: an extension
COPY_MARK = 'has no copy at '   # in every missing-copy text (self-test parse)
_NAMED = 4                      # missing copies named per issue


@dataclass(frozen=True)
class MissingCopy:
    """A primitive cut by `side` without its image on `other_side`: centre and copy_centre [m] (its image),
    the material indices found there and at the image (0 = none), unsolved: exactly one of the two carries unknowns."""
    name: str
    side: str
    other_side: str
    centre: tuple
    copy_centre: tuple
    materials: tuple
    unsolved: bool


@dataclass(frozen=True)
class SideMismatch:
    """side_mismatch: the missing copies, the primitives beside destination unknowns without source ones (unpaired) and
    those whose outline on one side has no image on the other (outlines); empty tuples when the sides continue."""
    copies: tuple = ()
    unpaired: tuple = ()
    outlines: tuple = ()


def _primitives(names, shapes) -> list:
    """The resolved non-composite objects the named objects are made of (each once)."""
    found, seen, waiting = [], set(), list(names)
    while waiting:
        name = waiting.pop()
        if name in seen or name not in shapes:
            continue
        seen.add(name)
        kind = GEOMETRY_KINDS[shapes[name].kind]
        if kind.composite:
            waiting.extend(composite_inputs(kind, shapes[name].values))
        else:
            found.append(name)
    return sorted(found)


def _coordinates(points, face, window, side) -> list:
    """x, y, z arrays of points (m, d) on a face, moved 2 tolerances inside (side 1) or outside (side -1) the window."""
    axis, position, inward, tolerance = _cut_plane(face, window)
    coordinates = [points[:, index] for index in range(points.shape[1])] + [np.zeros(len(points))]
    coordinates[axis] = np.full(len(points), position + 2.0 * side * inward * tolerance)
    return coordinates[:3]


def _holds(name, shapes, box, coordinates) -> np.ndarray:
    """Bool per point: the object of extents `box` holds it (evaluated only inside the box)."""
    inside = np.ones(len(coordinates[0]), dtype=bool)
    for values, (lo, hi) in zip(coordinates, box):
        inside &= (values >= lo) & (values <= hi)
    rows = np.flatnonzero(inside)
    if rows.size:
        inside[rows] = contains_points_3d(name, shapes, *(values[rows] for values in coordinates))
    return inside


def _side_samples(boxes, face, window, per_direction) -> tuple:
    """(points (m, d) on the face over every box with its margin, [(first, shape)] per box, None for an empty one)."""
    axis, position, _, tolerance = _cut_plane(face, window)
    dimensions = len(window) // 2
    fractions = (np.arange(per_direction) + _SAMPLE_SHIFT) / per_direction
    blocks, places, first = [], [], 0
    for box in boxes:
        lines = []
        for index, (lo, hi) in enumerate(box):
            if index == axis:
                lines.append(np.array([position]))
                continue
            lo, hi = max(lo, window[index]), min(hi, window[dimensions + index])
            if hi - lo <= tolerance:
                break
            margin = _BOX_MARGIN * (hi - lo)
            lo, hi = max(lo - margin, window[index]), min(hi + margin, window[dimensions + index])
            lines.append(lo + (hi - lo) * fractions)
        if len(lines) < dimensions:
            places.append(None)
            continue
        points = np.stack([values.ravel() for values in np.meshgrid(*lines, indexing='ij')], axis=1)
        places.append((first, (per_direction,) * (dimensions - 1)))
        blocks.append(points)
        first += len(points)
    return (np.concatenate(blocks) if blocks else np.zeros((0, dimensions))), places


def _wrapped(points, window, axes, tolerance) -> np.ndarray:
    """points moved by whole periods into the window along the axes (indices) that are periodic themselves."""
    points = np.array(points, dtype=np.float64)
    dimensions = len(window) // 2
    for axis in axes:
        lo, period = window[axis], window[dimensions + axis] - window[axis]
        outside = (points[..., axis] < lo - tolerance) | (points[..., axis] > lo + period + tolerance)
        points[..., axis] = np.where(outside, lo + np.mod(points[..., axis] - lo, period), points[..., axis])
    return points


def _inverse(symmetry) -> SymmetryMap:
    return SymmetryMap(symmetry.kind, shift=tuple(-value for value in symmetry.shift), angle=-symmetry.angle,
                       centre=symmetry.centre, axis=symmetry.axis)


def _extension(name, shapes, box, face, window) -> bool:
    """Whether the primitive ends a little beyond the face in a flat side parallel to it (module header)."""
    axis, position, inward, tolerance = _cut_plane(face, window)
    outer, inner = (box[axis][0], box[axis][1]) if inward > 0.0 else (box[axis][1], box[axis][0])
    beyond, inside = inward * (position - outer), inward * (inner - position)
    return (beyond <= EXTENSION_FRACTION * inside
            and any(abs(value - outer) <= tolerance for value in axis_parallel_faces(name, shapes).get(face[0], ())))


def side_mismatch(shapes, selections, condition, window, *, solved=None, needs_source=False, outlines=False,
                  objects=(), periodic_axes=()) -> SideMismatch:
    """SideMismatch of the two sides of a PeriodicCondition on the window (lo..., hi...) [m]; None when undecided (a CAD
    solid at a side). shapes: the resolved geometry; selections: the expanded material selections
    (geometry.material_selections); solved: material indices (1 + position; 0 = no material) that carry unknowns, None =
    all; needs_source: the build pairs every destination unknown with a source one; outlines: the mesher needs the
    outlines of the `objects` on both sides alike; periodic_axes: indices of the axes along the side that are periodic
    themselves, where the image of a shifted pair wraps."""
    dimensions = len(window) // 2
    painted = [name for entities in selections if entities is not None for name in entities]
    solids = [name for name in dict.fromkeys(painted)
              if name in shapes and GEOMETRY_KINDS[shapes[name].kind].entity_kind == 'domain']
    pair = (condition.source_face, condition.destination_faces[0])
    boxes = {name: _extents(name, shapes, dimensions)
             for name in dict.fromkeys((*solids, *(objects if outlines else ())))}

    def reaches(box, face):
        axis, position, _, tolerance = _cut_plane(face, window)
        return box[axis][0] <= position + 2.0 * tolerance and box[axis][1] >= position - 2.0 * tolerance

    primitives = _primitives(boxes, shapes)
    leaf_boxes = {name: _extents(name, shapes, dimensions) for name in primitives}
    primitives = [name for name in primitives if any(reaches(leaf_boxes[name], face) for face in pair)]
    if not primitives:
        return SideMismatch()
    if any(shapes[name].kind == CAD_KIND for name in primitives):
        return None
    share = (SIDE_SAMPLES / len(primitives)) ** (1.0 / (dimensions - 1))
    per_direction = int(min(_SAMPLES[dimensions], max(_FEWEST[dimensions], share)))
    order = material_paint_order(selections)

    def material_at(coordinates):
        image = np.zeros(len(coordinates[0]), dtype=np.int32)
        for index in order:
            for name in selections[index]:
                if name == 'all':
                    image[:] = index + 1
                elif name in boxes and name in solids:
                    image[_holds(name, shapes, boxes[name], coordinates)] = index + 1
        return image

    def carries(image):
        return np.ones(len(image), dtype=bool) if solved is None else np.isin(image, solved)

    copies, unpaired, unmatched = [], [], []
    for face, other, symmetry in ((pair[0], pair[1], condition.symmetry),
                                  (pair[1], pair[0], _inverse(condition.symmetry))):
        here = [name for name in primitives if reaches(leaf_boxes[name], face)]
        points, places = _side_samples([leaf_boxes[name] for name in here], face, window, per_direction)
        if not len(points):
            continue
        tolerance = _cut_plane(face, window)[3]
        mapped = symmetry.points(points)
        images = _wrapped(mapped, window, periodic_axes, tolerance)
        inside, image_inside = _coordinates(points, face, window, 1), _coordinates(images, other, window, 1)
        labels, image_labels = material_at(inside), material_at(image_inside)
        differs = labels != image_labels
        solved_here, solved_there = carries(labels), carries(image_labels)
        if outlines:
            keys = [_object_key(objects, shapes, boxes, coordinates) for coordinates in (inside, image_inside)]
            wraps = (images - mapped).sum(axis=1)
        outside = _coordinates(points, face, window, -1)
        for name, place in zip(here, places):
            if place is None:
                continue
            first, shape = place
            rows = slice(first, first + math.prod(shape))
            if outlines and _outline_differs(*(key[rows].reshape(shape) for key in keys),
                                             wraps[rows].reshape(shape), tolerance):
                unmatched.append((name, face))
            if not differs[rows].any():
                continue
            box, at = leaf_boxes[name], [values[rows] for values in inside]
            held = _holds(name, shapes, box, at) & differs[rows]
            lone = held & ~_holds(name, shapes, box, [values[rows] for values in image_inside])
            lone &= _holds(name, shapes, box, [values[rows] for values in outside])
            split = solved_here[rows] != solved_there[rows]
            if lone.any() and not _extension(name, shapes, box, face, window):
                rank = lone & split if (lone & split).any() else lone
                sample = int(np.flatnonzero(rank)[0])
                centre = np.array([0.5 * (lo + hi) if math.isfinite(lo) and math.isfinite(hi)
                                   else 0.5 * (window[index] + window[dimensions + index])
                                   for index, (lo, hi) in enumerate(box)])
                copy = symmetry.points(centre[None, :])[0] + (images - mapped)[first + sample]   # the copy missed there
                copies.append(MissingCopy(name, face, other, tuple(centre.tolist()), tuple(copy.tolist()),
                                          (int(labels[rows][sample]), int(image_labels[rows][sample])),
                                          bool((lone & split).any())))
            elif needs_source and held.any():   # pair[1] = the destination: its unknowns need partners at the source
                orphan = solved_there[rows] & ~solved_here[rows] if face == pair[0] else (
                    solved_here[rows] & ~solved_there[rows])
                if (held & orphan).any():
                    unpaired.append((name, face))
    return SideMismatch(tuple(copies), tuple(unpaired), tuple(unmatched))


def _object_key(objects, shapes, boxes, coordinates) -> np.ndarray:
    """uint64 per point: a hash of the set of objects that hold it."""
    weights = np.random.default_rng(0).integers(1, 1 << 63, size=max(len(objects), 1), dtype=np.uint64)
    key = np.zeros(len(coordinates[0]), dtype=np.uint64)
    for name, weight in zip(objects, weights):
        key[_holds(name, shapes, boxes[name], coordinates)] ^= weight
    return key


def _outline_differs(key, image_key, wraps, tolerance) -> bool:
    """Whether an outline (neighbouring samples in different objects) lies on one side only; wraps [m]: by how much each
    image was wrapped (images across a wrap are no neighbours: two copies of one object meet there)."""
    return any((((np.diff(key, axis=axis) != 0) != (np.diff(image_key, axis=axis) != 0))
                & (np.abs(np.diff(wraps, axis=axis)) <= tolerance)).any() for axis in range(key.ndim))


# ---- validation of a model ----
def _axis_condition(axis, window, cell_shift=0.0) -> PeriodicCondition:
    """The plain periodic pair lo -> hi of an axis 'x' / 'y' / 'z'; cell_shift [m]: of a slanted cell, y_lo -> y_hi
    moves x by it."""
    dimensions = len(window) // 2
    index = 'xyz'.index(axis)
    shift = [window[dimensions + other] - window[other] if other == index else 0.0 for other in range(dimensions)]
    if axis == 'y' and cell_shift:
        shift[0] = wrapped_shift(cell_shift, window[dimensions] - window[0])
    shift = tuple(shift)
    return PeriodicCondition(f'periodic {axis}', f'{axis}_lo', (f'{axis}_hi',), 1.0,
                             SymmetryMap('translation', shift=shift), 1)


def _periodic_axes(vctx, physics_spec, physics_type, settings_values, dimensions) -> tuple:
    """(axes the physics' settings or its periodic face features make periodic (the periodic_condition features: their
    own conditions), the DomainRequirements.periodic_shift [m] of its y pair)."""
    axes, shift = set(), 0.0
    if physics_type.domain_requirements is not None:
        try:
            requirements = physics_type.domain_requirements(settings_values)
            axes.update(requirements.periodic_axes)
            shift = requirements.periodic_shift
        except (ValueError, TypeError):   # reported by the physics' own checks
            pass
    axes.update(axis for axis in 'xyz' if settings_values.get(f'bc_{axis}_lo') == 'periodic'
                and settings_values.get(f'bc_{axis}_hi') == 'periodic')
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'periodic':
            try:
                faces = set(expand_entities(vctx.spec, feature.selection))
            except (ValueError, TypeError):
                continue
            axes.update(axis for axis in 'xyz' if {f'{axis}_lo', f'{axis}_hi'} <= faces)
    return tuple(axis for axis in 'xyz'[:dimensions] if axis in axes), shift


def _length(value, scale) -> str:
    return f'{0.0 if abs(value) <= 1e-9 * scale else value:.6g}'


def _place(point, scale) -> str:
    return f"({', '.join(_length(value, scale) for value in point)}) m"


def _copy_text(copy, names, scale) -> str:
    here, there = (repr(names[index - 1]) if index else 'nothing' for index in copy.materials)
    return (f"'{copy.name}' (centre {_place(copy.centre, scale)}) is cut by {copy.side} ({here}) and {copy.other_side} "
            f'{COPY_MARK}{_place(copy.copy_centre, scale)} (there {there})')


def _copies_text(copies, names, scale) -> str:
    more = f'; and {len(copies) - _NAMED} more' if len(copies) > _NAMED else ''
    return '; '.join(_copy_text(copy, names, scale) for copy in copies[:_NAMED]) + more


def periodic_side_issues(vctx) -> list:
    """Issues of the periodic pairs of every physics (module header): error for a missing copy where one side carries
    unknowns and the other does not, or where the build refuses the pair; warning where only the material differs (once
    per pair and set of objects)."""
    spec, window = vctx.spec, spec_window(vctx) if vctx.spec.domain.size_y is not None else None
    if window is None or vctx.geometry_errors or (vctx.domain_map is not None and vctx.domain_map.mapped):
        return []
    dimensions, scale = len(window) // 2, max(window)
    selections = material_selections(spec)
    names = [material.name for material in spec.materials]
    issues, warned, kept = [], set(), {}
    for physics_spec, physics_type in known_physics(spec, vctx.registry):
        settings_values = vctx.values(physics_type.settings, physics_spec.settings)
        kind = mesh_kind_of(vctx, physics_spec)
        if settings_values is None or kind not in (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH):
            continue
        axes, shift = _periodic_axes(vctx, physics_spec, physics_type, settings_values, dimensions)
        conditions = ([_axis_condition(axis, window, shift) for axis in axes]
                      + validation_conditions(vctx, physics_spec))
        if not conditions:
            continue
        mesh_spec = spec.find_mesh(physics_spec)
        outlines = kind == TETRAHEDRON_MESH and mesh_spec.mesher == 'gmsh' and mesh_spec.sweep_axis == 'none'
        solved = None
        if physics_type.solved_materials is not None:
            carrying = set(physics_type.solved_materials(spec, settings_values))
            solved = tuple(index + 1 for index, name in enumerate(names) if name in carrying)
        for condition in conditions:
            pair = f'{condition.source_face} / {condition.destination_faces[0]}'
            key = (condition.source_face, condition.destination_faces, condition.symmetry, solved, outlines,
                   physics_type.pairs_solved_sides)
            if key not in kept:
                normal = condition.source_face[0]
                kept[key] = side_mismatch(
                    vctx.shapes, selections, condition, window, solved=solved,
                    needs_source=physics_type.pairs_solved_sides and kind != TENSOR_MESH,
                    outlines=outlines and condition.symmetry.kind == 'translation',
                    objects=tagged_objects(spec, vctx.shapes) if outlines else (),
                    periodic_axes=tuple('xyz'.index(axis) for axis in axes if axis != normal))
            found = kept[key]
            if found is None:
                continue
            path = ('physics', physics_spec.name)
            head = f"the periodic sides {pair} of '{physics_spec.name}' do not continue each other: "
            advice = ' Draw the copy there, or end the object at the side.'
            broken = [copy for copy in found.copies if copy.unsolved]
            others = [copy for copy in found.copies if not copy.unsolved]
            if broken:
                issues.append(Issue('error', path, f'{head}{_copies_text(broken, names, scale)}: solved material on '
                                                   f'one side meets a void on the other.{advice}'))
            cut = {copy.name for copy in broken}
            unpaired = sorted({name for name, _ in found.unpaired} - cut)
            if unpaired and not broken:
                issues.append(Issue('error', path, (
                    f"{head}along {', '.join(map(repr, unpaired))} the solved material reaches "
                    f'{condition.destination_faces[0]} opposite a void at {condition.source_face}, where its unknowns '
                    'have no partner. Move the cell so that the void lies inside it, or on '
                    f'{condition.destination_faces[0]} only')))
            outline = sorted({name for name, _ in found.outlines} - cut)
            if outline:
                issues.append(Issue('error', path, (
                    f"{head}the outline of {', '.join(map(repr, outline))} on one side has no image on the other"
                    + (f' ({_copies_text(others, names, scale)})' if others else '')
                    + ", and mesher 'gmsh' then cannot make matching faces. Draw the copy, move the cell, or use "
                      "mesher 'builtin'")))
            elif others:
                seen = (pair, tuple(copy.name for copy in others))
                if seen not in warned:
                    warned.add(seen)
                    issues.append(Issue('warning', path, f'{head}{_copies_text(others, names, scale)}: the run solves '
                                                         f'the cut object without its other part.{advice}'))
    return issues
