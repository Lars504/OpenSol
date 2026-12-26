"""Where the drawing alone tells that a film goes between two touching objects: the neighbour's material has no data
of a solid and counts as empty space (film types on a drawn solid). For check; the build leaves the materials found here
out of its own warning, which counts mesh faces (_film_notes) and alone covers the films by direction of a 3D model."""
# The box that two objects share, a hair larger, is sampled on a grid of centres painted as the build paints them. Two
# neighbouring centres in the coated and the bare object touch when that still holds after _ZOOMS finer grids between
# them: a gap wider than their distance / _FINE^_ZOOMS shows as a third thing in between.
import numpy as np

from ...model.geometry import (bounding_box, domain_object_rasterizer, domain_size, domain_size_z, expand_entities,
                               material_selections, paint_material_index, z_extent)
from .definition_common import FILM_FEATURE

_CENTRES = {2: 64, 3: 20}                      # per axis of the shared box
_FINE, _ZOOMS, _TRIED = 32, 3, 6               # centres of a finer grid, how often, at how many places
_HAIR = 1e-6                                   # of the window: boxes this close may touch
_FACES = {(1, 1): 'coat_top', (1, -1): 'coat_underside', (0, 1): 'coat_side', (0, -1): 'coat_side'}    # of (r, z)


def touching_materials(spec, shapes, parameters, physics_spec, bare_materials, empty_materials, uncoated) -> list:
    """[(material name, its object or None: everywhere, coated object)] of the bare materials that touch the film,
    one per pair of objects. bare / empty materials: names; uncoated: names of the objects marked as solids; shapes:
    geometry.resolve_geometry."""
    numbers = {material.name: number for number, material in enumerate(spec.materials, start=1)}
    bare = [name for name in numbers if name in bare_materials]
    films = _films(spec, physics_spec)
    if not bare or not films:
        return []
    size = [*domain_size(spec, parameters), domain_size_z(spec, parameters)]
    size = np.array(size if size[2] is not None else size[:2], dtype=np.float64)
    paint = _Paint(spec, shapes, {numbers[name] for name in empty_materials if name in numbers}, uncoated,
                   [name for film in films for name in film[0]])
    found, selections = [], material_selections(spec, failed=[])
    for name in bare:
        objects = selections[numbers[name] - 1]
        for other in (None,) if 'all' in objects else objects:
            for coated, faces in films:
                found += [(name, other, body) for body in coated
                          if (box := _shared_box(shapes, body, other, size)) is not None
                          and _touch(paint, box, body, numbers[name], other, faces)]
    return list(dict.fromkeys(found))


def _films(spec, physics_spec) -> list:
    """[(coated objects, names of the faces not coated)] of the film features; not those by direction in 3D."""
    films = []
    for feature in physics_spec.features:
        if feature.enabled and feature.type == FILM_FEATURE and feature.params.get('coated_faces', 'all') == 'all':
            try:
                names = expand_entities(spec, feature.selection)
            except (ValueError, TypeError):    # reported at the selection
                continue
            films.append((names, {face for face in set(_FACES.values()) if feature.params.get(face, True) is False}))
    return films


def _box(shapes, name, n_axes):
    """(low, high) corners of a drawn object, None when it did not resolve."""
    try:
        x0, y0, x1, y1 = bounding_box(name, shapes)
        z0, z1 = z_extent(name, shapes) if n_axes == 3 else (0.0, 0.0)
    except (ValueError, KeyError):             # an outer face, a failed object: reported there
        return None
    return np.array([x0, y0, z0][:n_axes], dtype=np.float64), np.array([x1, y1, z1][:n_axes], dtype=np.float64)


def _shared_box(shapes, body, other, size):
    """(low, high) of what the boxes of two objects share within the window (other None: the window), None apart."""
    hair, first = _HAIR * size.max(), _box(shapes, body, len(size))
    second = (np.zeros(len(size)), size) if other is None else _box(shapes, other, len(size))
    if first is None or second is None:
        return None
    low = np.maximum(np.maximum(first[0], second[0]) - hair, 0.0)
    high = np.minimum(np.minimum(first[1], second[1]) + hair, size)
    if not (high > low).all():
        return None
    step = 1.1 * (high - low) / _CENTRES[len(size)]     # one centre outside, where one object lies within the other
    return np.maximum(low - step, 0.0), np.minimum(high + step, size)


class _Paint:
    """What is drawn at grids of points."""

    def __init__(self, spec, shapes, empty, uncoated, coated):
        self.selections, self.shapes = material_selections(spec), shapes
        self.empty, self.uncoated, self.coated = sorted(empty), uncoated, coated

    def __call__(self, axes, body, number, other) -> tuple:
        """(in the coated body, in the bare object), bool per point of the grid of axes."""
        shape = tuple(len(axis) for axis in axes[:2])
        layers = [self._layer(axes, z, shape, body, number, other) for z in (axes[2] if len(axes) == 3 else (None,))]
        inside, bare = (np.stack(part, axis=-1) for part in zip(*layers))
        return (inside, bare) if len(axes) == 3 else (inside[..., 0], bare[..., 0])

    def _layer(self, axes, z, shape, body, number, other):
        window_mask = domain_object_rasterizer(self.shapes, axes[0], axes[1], np, z=z)

        def union(names):
            mask = np.zeros(shape, dtype=bool)
            for name in names:
                part = window_mask(name)
                if part is not None:
                    mask[part[0]] |= part[1]
            return mask
        index = paint_material_index(self.selections, window_mask, shape, np)
        full = ~np.isin(index, self.empty)
        bare = (index == number) & ~(union(self.coated) & full) & ~union(self.uncoated)
        return union([body]) & full, bare if other is None else bare & union([other])


def _touch(paint, box, body, number, other, bare_faces) -> bool:
    count = _CENTRES[len(box[0])]
    axes = [low + (np.arange(count) + 0.5) * (high - low) / count for low, high in zip(*box)]
    inside, bare = paint(axes, body, number, other)
    for axis in range(len(axes)):
        below, above = ([slice(None)] * len(axes) for _ in range(2))
        below[axis], above[axis] = slice(None, -1), slice(1, None)
        below, above = tuple(below), tuple(above)
        for direction, places in ((1, inside[below] & bare[above]), (-1, bare[below] & inside[above])):
            if _FACES.get((axis, direction)) in bare_faces:
                continue
            places = np.argwhere(places)
            for place in places[np.linspace(0, len(places) - 1, min(_TRIED, len(places))).astype(int)]:
                if _without_gap(paint, axes, axis, place, body, number, other):
                    return True
    return False


def _without_gap(paint, axes, axis, place, body, number, other) -> bool:
    """No third thing between the centre `place` and the next one along the axis, down to the finest grid."""
    line = [values[index:index + 1] for values, index in zip(axes, place)]
    low, high = axes[axis][place[axis]], axes[axis][place[axis] + 1]
    for _ in range(_ZOOMS):
        line[axis] = np.linspace(low, high, _FINE)
        inside, bare = (part.reshape(-1) for part in paint(line, body, number, other))
        changes = np.flatnonzero((inside[:-1] & bare[1:]) | (bare[:-1] & inside[1:]))
        if not len(changes):
            return False
        low, high = line[axis][changes[0]], line[axis][changes[0] + 1]
    return True


def contact_text(contacts) -> str:
    """The warning of touching_materials' list for one material."""
    material = contacts[0][0]
    pairs = [f"'{body}' touches " + ('it' if other is None else f"'{other}'") for _, other, body in contacts]
    shown = ', '.join(pairs[:3]) + (f' and at {len(pairs) - 3} more places' if len(pairs) > 3 else '')
    return (f"the material '{material}' has no data of a solid and is taken as empty space, so the film also covers the "
            f"faces where {shown}. If it is a solid, select its objects in an uncoated_solid feature; if it is empty, name the "
            "material 'vacuum' or 'air'")
