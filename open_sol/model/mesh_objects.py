"""Does a built element mesh hold what is drawn? Objects without an element, or whose elements fill far more or less
than the drawn volume (area), are refused before the solve (meshing.make_domain): the run would go on with another
device. Host numpy only."""
# An element belongs to an object by its centroid (tetrahedral_meshing.element_membership, triangle_meshing.
# element_masks), so an object that no element edge follows, and that is thinner than the elements, vanishes without a
# word: every mesh kind has such cases (builtin bricks, loose objects of a polar grid, outlines below h_min).
# Judged: domain objects that a material or a feature of the mesh's physics selects, and the plain parts of composites
# among them (a union hides a lost part in its volume). Never a false alarm for an object that changes nothing: one
# outside the window, or covered by later materials or by the rest of its composite (_visible tests the drawn points).
# The drawn size is sampled; the coarse sample decides unless its share is doubtful.
import itertools

import numpy as np

from ..core.constants import TRIANGLE_MESH
from .geometry import (CAD_KIND, GEOMETRY_KINDS, ResolvedShape, axis_parallel_faces, bounding_box, contains_points_3d,
                       drawn_object, expand_entities, is_array_copy, mask_objects, material_paint_order,
                       material_selections, primitive_names, rasterize, z_extent)

SIZE_SHARES = (0.5, 2.0)      # meshed / drawn volume outside: refused
_CLEAR_SHARES = (0.7, 1.4)    # shares of the coarse sample that need no fine one
_SAMPLES = {2: (32, 512), 3: (10, 64)}   # sample points per side of the bounding box: coarse, fine
FACE_SHIFT = 0.05             # loose_faces: a flat face this many cells off the element planes is told
BRICK_POINTS = 2_000_000      # ... with the volume error, for at most this many tetrahedra in the bounding box
_VISIBLE_SHARE = 0.01         # of an object's drawn points that must matter: less is round-off on a shared face


def judged_objects(spec, shapes, features=()) -> list:
    """Names of the objects to judge (module header): what the materials and the selections in `features` (lists of
    entities) name, and the plain parts of the composites among them; no CAD solid (gmsh keeps its volumes)."""
    selected = material_selections(spec, failed=()) + [_expanded(spec, entities) for entities in features]
    names = []
    for name in dict.fromkeys(name for entities in selected for name in entities):
        if name in shapes and GEOMETRY_KINDS[shapes[name].kind].entity_kind == 'domain':
            names += [name, *(part for part in primitive_names(name, shapes) if not is_array_copy(part))]
    masks = mask_objects(spec)
    return [name for name in dict.fromkeys(names) if shapes[name].kind != CAD_KIND and name not in masks]


def _expanded(spec, entities) -> list:
    try:
        return expand_entities(spec, entities)
    except (ValueError, TypeError):   # validate reports it
        return []


def _inside(name, shapes, points) -> np.ndarray:
    """Bool per point (n, 2 | 3) inside a domain object, by the rule of the element tags."""
    test = rasterize if points.shape[1] == 2 else contains_points_3d
    return np.asarray(test(name, shapes, *points.T, *((np,) if points.shape[1] == 2 else ())), dtype=bool)


def _drawn_points(name, shapes, window, per_side) -> tuple:
    """(the points inside the object of a midpoint lattice over its bounding box cut to the window (x0, y0(, z0), x1,
    ...) [m], the volume or area one of them stands for)."""
    size = len(window) // 2
    x0, y0, x1, y1 = bounding_box(name, shapes)
    ends = [(x0, x1), (y0, y1)] + ([z_extent(name, shapes)] if size == 3 else [])
    low = np.maximum([low for low, _ in ends], window[:size])
    high = np.minimum([high for _, high in ends], window[size:])
    if not (high > low).all():
        return np.zeros((0, size)), 0.0
    steps = (high - low) / per_side
    lattice = np.stack(np.meshgrid(*(np.arange(per_side) + 0.5,) * size, indexing='ij'), axis=-1).reshape(-1, size)
    points = low + lattice * steps
    return points[_inside(name, shapes, points)], float(np.prod(steps))


def _visible(name, spec, shapes, points, selections, featured) -> bool:
    """True when the object makes a difference at its drawn points: without it another material is there, or a point
    leaves or joins an object of `featured` (names selected by features)."""
    three = points.shape[1] == 3
    nothing = ResolvedShape(name, 'sphere' if three else 'circle',
                            {'cx': np.inf, 'cy': np.inf, 'r': 0.0, **({'cz': np.inf} if three else {})})
    without = {**shapes, name: nothing}
    needed = _VISIBLE_SHARE * len(points)
    for other in featured:
        if name in (other, *primitive_names(other, shapes)) and np.count_nonzero(
                _inside(other, shapes, points) != _inside(other, without, points)) > needed:
            return True
    blank = [False] + [not _is_blank(material) for material in spec.materials]

    def painted(resolved):
        index = np.zeros(len(points), dtype=np.int64)
        for number in material_paint_order(selections):
            for entity in selections[number]:
                if entity == 'all':
                    index[:] = number + 1
                elif (entity in resolved and GEOMETRY_KINDS[resolved[entity].kind].entity_kind == 'domain'
                      and resolved[entity].kind != CAD_KIND):
                    index[_inside(entity, resolved, points)] = number + 1
        return np.where(np.array(blank)[index], index, 0)
    return np.count_nonzero(painted(shapes) != painted(without)) > needed


def _is_blank(material) -> bool:
    """True for a material that is as good as none: air or vacuum without other properties."""
    from ..materials import base_entry   # inside the function: the library imports physics.em
    values = [value for value in (material.properties or {}).values() if value is not None]
    return base_entry(material.library) in (None, '', 'air') and all(str(value) in ('1', '1.0') for value in values)


def misfits(spec, shapes, window, meshed, features=()) -> list:
    """[(name, meshed / drawn volume or area)] of the judged objects the mesh loses or holds at a wrong size. meshed:
    name -> volume (2D: area) of its elements inside the window; objects missing there are not judged. A lost object
    that is also selected as a part of its composite is listed by its own name only."""
    found, selections = [], material_selections(spec, failed=())
    featured = [name for entities in features for name in _expanded(spec, entities) if name in shapes
                and GEOMETRY_KINDS[shapes[name].kind].entity_kind == 'domain' and shapes[name].kind != CAD_KIND]
    for name in judged_objects(spec, shapes, features):
        if name not in meshed:
            continue
        for per_side, clear in zip(_SAMPLES[len(window) // 2], (_CLEAR_SHARES, SIZE_SHARES)):
            points, each = _drawn_points(name, shapes, window, per_side)
            share = meshed[name] / (len(points) * each) if len(points) else None
            if share is not None and clear[0] <= share <= clear[1] or each == 0.0:
                break
        else:   # no points: an object that holds nothing (an empty intersection)
            if share is not None and _visible(name, spec, shapes, points, selections, featured):
                found.append((name, share))
    names = {name for name, _ in found}
    return [(name, share) for name, share in found if drawn_object(name) == name or drawn_object(name) not in names]


def meshed_sizes(mesh, spec, shapes, features=()) -> dict:
    """{name: volume (triangles: area) of its elements inside the window} of the judged objects of a built mesh."""
    names = judged_objects(spec, shapes, features)
    if hasattr(mesh, 'pml_faces'):
        from .triangle_meshing import element_masks
        window = mesh.pml_faces == 0
        sizes = mesh.areas()[window]
        return {name: float(sizes[mask].sum()) for name, mask in element_masks(
            shapes, names, mesh.window, mesh.centroids()[window]).items()}
    from .tetrahedral_meshing import element_membership
    if mesh.film_only:
        from ..fem.film_skin import enclosed_volume
        return {name: enclosed_volume(mesh, element_membership(mesh, name, shapes)) for name in names}
    window, volumes = mesh.window_elements(), mesh.volumes()
    known = mesh.object_volumes or {}
    return {name: known[name] if name in known else
            float(volumes[element_membership(mesh, name, shapes) & window].sum()) for name in names}


def _brick_volume(name, shapes, edges, window) -> float:
    """Volume [m^3] inside the window of the builtin tetrahedra over `edges` (node coordinates along x, y, z) whose
    centroid is in a domain object; None above BRICK_POINTS of them in its bounding box."""
    x0, y0, x1, y1 = bounding_box(name, shapes)
    centres, widths = [], []
    for axis, low, high in zip(range(3), (x0, y0, z_extent(name, shapes)[0]), (x1, y1, z_extent(name, shapes)[1])):
        nodes = np.asarray(edges[axis])
        keep = ((nodes[1:] > max(low, window[axis])) & (nodes[:-1] < min(high, window[axis + 3]))
                & (nodes[:-1] >= window[axis] - 1e-9 * (nodes[-1] - nodes[0]))
                & (nodes[1:] <= window[axis + 3] + 1e-9 * (nodes[-1] - nodes[0])))
        centres.append(nodes[:-1][keep])
        widths.append(np.diff(nodes)[keep])
    counts = [len(values) for values in centres]
    if 6 * np.prod(counts, dtype=np.float64) > BRICK_POINTS:
        return None
    volumes = np.einsum('i,j,k->ijk', *widths).ravel() / 6.0
    total = 0.0
    for fractions in itertools.permutations((0.25, 0.5, 0.75)):   # the centroids of the 6 tetrahedra of a box
        points = np.meshgrid(*(low + fraction * width for low, fraction, width in zip(centres, fractions, widths)),
                             indexing='ij')
        inside = np.asarray(contains_points_3d(name, shapes, *(values.ravel() for values in points)), dtype=bool)
        total += float(volumes[inside].sum())
    return total


def loose_faces(spec, shapes, edges, window, features=()) -> list:
    """[(name, axis, position [m], shift [m], shift / cell there, relative volume error or None)] of the judged objects
    with a flat face more than FACE_SHIFT cells off the planes `edges` (x, y, z node coordinates) of builtin
    tetrahedra, the worst face of each. Round and tilted surfaces are not listed: centroid tags keep their staircase
    within a fraction of a cell, and misfits refuses the objects too small for it."""
    found = []
    for name in judged_objects(spec, shapes, features):
        worst = None
        for part in primitive_names(name, shapes):
            for axis, positions in axis_parallel_faces(part, shapes).items():
                index = 'xyz'.index(axis)
                nodes = np.asarray(edges[index])
                for position in positions:
                    if not window[index] < position < window[index + 3]:
                        continue
                    upper = int(np.clip(np.searchsorted(nodes, position), 1, len(nodes) - 1))
                    shift = min(position - nodes[upper - 1], nodes[upper] - position)
                    cells = shift / (nodes[upper] - nodes[upper - 1])
                    if cells > FACE_SHIFT and (worst is None or cells > worst[3]):
                        worst = (axis, float(position), float(shift), float(cells))
        if worst is not None:
            points, each = _drawn_points(name, shapes, window, _SAMPLES[3][1])
            meshed = _brick_volume(name, shapes, edges, window) if len(points) else None
            found.append((name, *worst, None if meshed is None else meshed / (len(points) * each) - 1.0))
    return found


def refuse_misfits(spec, mesh_spec, mesh, shapes, sizing_values, model_check) -> None:
    """model_check.refuse for the misfits of a built triangle / tetrahedron mesh; sizing_values: its evaluated settings
    (meshing.mesh_values)."""
    features = [feature.selection for physics in spec.physics_on(mesh_spec.name) for feature in physics.features
                if feature.enabled and isinstance(feature.selection, (list, tuple))]
    found = misfits(spec, shapes, mesh.window, meshed_sizes(mesh, spec, shapes, features), features)
    if not found:
        return
    measure = 'area' if sizing_values['kind'] == TRIANGLE_MESH else 'volume'
    listed = [f"'{name}' has no element" if share == 0.0 else
              f"the elements of '{name}' fill {100.0 * share:.0f} % of its drawn {measure}"
              for name, share in found[:4]]
    more = f' and {len(found) - 4} more objects' if len(found) > 4 else ''
    model_check.refuse(
        f"mesh '{mesh_spec.name}': {', '.join(listed)}{more}. The elements there do not follow the "
        f'drawing and are too large for it. {_remedy(sizing_values)}',
        'such an object is missing, or has the wrong size, in the whole run')


def _remedy(values) -> str:
    """The way to get a lost object onto a mesh of these settings (its kind)."""
    triangles, swept = values['kind'] == TRIANGLE_MESH, values['sweep_axis'] == 'z'
    if not triangles and swept and values['polar_segments']:
        return ('Draw it as a circle or an ellipse about the polar axis (the middle of the domain), or set '
                'polar_segments to 0: free triangles follow every shape with vertical walls. A flat object needs a '
                'refinement with dx_z at most half its height')
    size = "Refine it (mesh mode 'nonuniform', a refinement on the object) to at most half its smallest side"
    if not triangles and (swept or values['mesher'] == 'builtin'):
        size += ', for a flat object by dx_z alone'
    floor = '' if not (triangles or swept or values['mesher'] == 'gmsh') else (
        ', with the minimum element size h_min below that')
    return f'{size}{floor}, or remove it'
