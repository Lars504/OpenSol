"""Swept prism-layer tetrahedra of 'tetrahedra' MeshSpecs with sweep_axis 'z': the xy footprint
meshed by the 2D triangle mesher, extruded through graded z layers and split into tetrahedra (fem.prism_layers); the
sizing rules, the element-count estimate and the entity tags; with MeshSpec.polar_segments the footprint is a
structured polar grid instead (segment-periodic: a sliding interface's surface). Host numpy only."""
# In-plane sizes are the triangle rules (dx = h_max, refinement dx inside / along their objects' footprints over the
# whole height, curvature_factor, h_min, the physics' edge sizes as outline sizes); the layers are the z part of
# meshing.graded_window_edges (keep_uniform=False: object z faces always snapped) plus the PML shell cells of dx; the
# x / y PML ring is the triangle ring of pml_layers. Vertical-walled primitives (boxes, z cylinders, untapered z prisms,
# untapered x / y rectangles) conform; spheres, other x / y prisms and tapers are tagged per element (a staircase).
# Polar footprint (polar_segments N): fem.prism_layers.polar_footprint about the z axis through the window centre, rings
# at the centred circles (polar_circles) graded by dx / refinement dx (polar_ring_radii, stored in the sizing: the one
# rule of mesher and estimate), a box ring to the window sides; prisms split by arrow keys (arrow_prism_mesh), never by
# node order (a closed ring has no node order that is invariant under a turn). Only the centred circles and
# window-filling boxes conform; everything else is tagged per element (polar_unfollowed).
# MeshSpec.geometry_order 2: tetrahedral_meshing.swept_solids bends the edges on the conforming curved walls after the
# split (both footprints: their outline nodes lie on the circles / ellipses / corner arcs).
import hashlib
import math
import time
from dataclasses import dataclass, replace

import numpy as np

from ..core.constants import FACES, TETRAHEDRON_MESH
from ..fem.mesh3d import PLANE_TOLERANCE
from ..fem.prism_layers import (arrow_prism_mesh, periodic_order_key, polar_footprint, swept_counts,
                                swept_tetrahedron_mesh)
from .geometry import (CAD_KIND, GEOMETRY_KINDS, PRISM_KINDS, ResolvedShape, _footprint, contains_points_3d,
                       domain_size, domain_size_z, is_plain, primitive_names, rasterize, rasterize_window, z_extent)

SWEPT_FACES = ('z_lo', 'z_hi')   # the face_sizes a swept mesh takes (as z layer bands)


@dataclass(frozen=True)
class Footprint:
    """The xy footprint of a 3D model's shapes for the 2D mesher: sized = every shape with 3D primitives as plain 2D
    ones (box -> rectangle, z cylinder / sphere -> circle, x / y prisms and tapers -> their footprint); outlined = the
    primitives with vertical side walls (their outlines go into the PSLG); unswept = the other primitives."""
    sized: dict
    outlined: dict
    unswept: tuple


def footprint_shapes(shapes) -> Footprint:
    """Footprint of resolved 3D shapes (composites, points and lines kept as they are in `sized`)."""
    sized, outlined, unswept = {}, {}, []
    for name, shape in shapes.items():
        kind = GEOMETRY_KINDS[shape.kind]
        if kind.entity_kind != 'domain' or kind.composite:
            sized[name] = shape
            continue
        flat, vertical = _footprint_shape(shape)
        sized[name] = flat
        if vertical:
            outlined[name] = flat
        else:
            unswept.append(name)
    return Footprint(sized, outlined, tuple(unswept))


def _footprint_shape(shape) -> tuple:
    """(plain 2D ResolvedShape of a 3D primitive's xy footprint, True when its side walls are vertical)."""
    values = shape.values
    if shape.kind in ('box', CAD_KIND):   # a CAD solid: its bounding box, sized only (validate refuses it here)
        return (ResolvedShape(shape.name, 'rectangle', {key: values[key] for key in ('x0', 'y0', 'x1', 'y1')}),
                shape.kind == 'box')
    if shape.kind in ('cylinder_z', 'sphere'):   # a sphere: its equator disc, sized only
        return (ResolvedShape(shape.name, 'circle', {key: values[key] for key in ('cx', 'cy', 'r')}),
                shape.kind == 'cylinder_z')
    if shape.kind in PRISM_KINDS and not is_plain(shape):
        rectangle = shape.kind == 'rectangle' or (shape.kind == 'rounded_rectangle' and not values['r'] > 0.0)
        return _footprint(shape), rectangle and not values.get('sidewall_angle')
    return shape, True   # an untapered z prism as drawn


def footprint_sizing(sizing):
    """meshing.TriangleSizing of the footprint of a swept TetrahedronSizing (x / y PML ring and periodic axes)."""
    from .meshing import TriangleSizing
    return TriangleSizing(
        h_max=sizing.h_max, h_min=sizing.h_min, growth=sizing.growth, curvature_factor=sizing.curvature_factor,
        object_sizes=dict(sizing.object_sizes),
        pml_widths={face: float(sizing.pml_widths.get(face) or 0.0) for face in FACES},
        pml_layers=int(sizing.pml_layers), mesher=sizing.mesher,
        periodic_axes=tuple(axis for axis in sizing.periodic_axes if axis in ('x', 'y')),
        boundary_layers=tuple(sizing.boundary_layers))


def footprint_size_field(triangle_sizing, footprint, edge_sizes):
    """fem SizeField of the footprint: triangle_meshing.mesher_size_field plus each edge-size object's primitive
    outlines at its edge size (a physics' mesh_edge_sizes act along the vertical walls)."""
    from .triangle_meshing import _outline_polylines, _primitives, mesher_size_field
    size_field = mesher_size_field(triangle_sizing, footprint.sized)
    for name, size in edge_sizes.items():
        shape = footprint.sized.get(name)
        if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            continue
        for primitive in _primitives(name, footprint.sized):
            for polyline in _outline_polylines(primitive, size):
                size_field.add_polyline(polyline, size)
    return size_field


# ---- sizing rules (meshing._element_sizing) ----
def swept_mesh_problem(mesh_spec, three_d) -> str:
    """'' when a MeshSpec with sweep_axis 'z' fits swept prism layers, else the first problem (not a tetrahedron mesh,
    size_points, x / y axes options, face sizes off the z faces)."""
    from ..core.constants import FACES_3D
    if not three_d or mesh_spec.kind != TETRAHEDRON_MESH:
        return "sweep_axis 'z' applies to tetrahedron meshes only (3D Cartesian models); set it to 'none'"
    if mesh_spec.size_points:
        return ("size_points do not apply to swept prism layers (sweep_axis 'z': in-plane sizes come from dx and the "
                "refinements, layers from the z grading); remove them or set sweep_axis 'none'")
    in_plane = sorted({axis_spec.axis for axis_spec in mesh_spec.axes if axis_spec.axis != 'z'})
    if in_plane:
        return (f"mesh axes options for {' / '.join(map(str, in_plane))} do not apply to swept prism layers (only z "
                'is graded, into the layers; in-plane sizes come from dx and the refinements); remove them')
    for index, entry in enumerate(mesh_spec.face_sizes):
        face = entry.entity if entry.entity in FACES_3D else entry.face
        if face not in SWEPT_FACES:
            return (f'face size {index + 1} ({entry.entity!r}): swept prism layers take face sizes on z faces only '
                    "(z_lo / z_hi, or an object's face z_lo / z_hi: bands of thin layers); use a refinement for "
                    'in-plane sizes')
    return ''


def swept_refinement_problem(refinement) -> str:
    """'' unless a meshing._Refinement gives dx_x / dx_y unlike its dx (the in-plane size is one size)."""
    for axis in ('x', 'y'):
        if axis in refinement.axis_dx and not math.isclose(refinement.axis_dx[axis], refinement.dx, rel_tol=1e-9):
            return (f'dx_{axis} must equal dx on swept prism layers (the triangle mesher takes one in-plane size); '
                    'give dx for the in-plane size and dx_z for the layer thickness')
    return ''


def layer_edges(spec, mesh_spec, parameters, shapes, sizing) -> np.ndarray:
    """Float64 z node coordinates [m] of the prism layers: meshing.graded_window_edges of z (keep_uniform=False, so
    object z faces are always layer planes) plus the PML shell cells of h_max."""
    from .meshing import graded_window_edges, shell_axis_edges
    window = graded_window_edges(spec, mesh_spec, parameters, shapes, sizing, axes='z', keep_uniform=False)['z']
    return shell_axis_edges(window, sizing.h_max, sizing.pml_widths['z_lo'], sizing.pml_widths['z_hi'])


# ---- mesher (tetrahedral_meshing.tetrahedralize) ----
def swept_tetrahedra(spec, parameters, shapes, sizing, names, region_of, timings):
    """fem TetrahedronMesh of a swept sizing: the footprint (triangle_meshing._plain_parts on the outlined primitives,
    footprint_size_field, periodic x / y sides matched), extruded through sizing.layer_edges and split (periodic order
    key on periodic x / y); entities by _swept_entities, regions = region_of at clamped centroids with the entity
    majority; timings gets footprint_triangles / prism_split / region_tags seconds. A polar sizing (polar_segments):
    _polar_tetrahedra."""
    if sizing.polar_segments:
        return _polar_tetrahedra(spec, parameters, shapes, sizing, names, region_of, timings)
    from .triangle_meshing import _periodic_axes, _plain_parts
    started = time.perf_counter()
    size_x, size_y = (float(length) for length in domain_size(spec, parameters))
    size_z = float(domain_size_z(spec, parameters))
    footprint = footprint_shapes(shapes)
    triangle_sizing = footprint_sizing(sizing)
    periodic = _periodic_axes(triangle_sizing)
    parts = _plain_parts(footprint.outlined, (0.0, 0.0, size_x, size_y), triangle_sizing, periodic,
                         size_field=footprint_size_field(triangle_sizing, footprint, sizing.edge_sizes))
    meshed = time.perf_counter()
    z_edges = np.asarray(sizing.layer_edges, dtype=np.float64)
    order_key = periodic_order_key(parts['points'], periodic) if periodic else None
    raw = swept_tetrahedron_mesh(parts['points'], parts['triangles'], z_edges,
                                 window=(0.0, 0.0, 0.0, size_x, size_y, size_z), order_key=order_key)
    split = time.perf_counter()
    raw = replace(raw, entities=_swept_entities(raw, shapes, footprint, parts, z_edges, size_z, names))
    region = raw.by_entity_majority(region_of(raw.inset_centroids()))
    timings.update(footprint_triangles=meshed - started, prism_split=split - meshed,
                   region_tags=time.perf_counter() - split)
    return replace(raw, region=np.asarray(region, dtype=np.int32), region_names=tuple(names))


def unswept_primitives(shapes, footprint, z_edges, size_z) -> tuple:
    """(set of primitive names tagged per element: no vertical walls, or a z face inside the window that is no layer
    plane, sorted z planes [m] bounding the entity bands: 0, size_z and the conforming z faces)."""
    slack = PLANE_TOLERANCE * max(float(size_z), float(np.ptp(z_edges)))
    unswept, planes = set(footprint.unswept), [0.0, float(size_z)]
    for name in footprint.outlined:
        faces = [float(value) for value in z_extent(name, shapes)
                 if math.isfinite(value) and slack < value < size_z - slack]
        if all(float(np.min(np.abs(z_edges - value))) <= slack for value in faces):
            planes += faces
        else:   # e.g. a film thinner than h_max / 4 whose faces merged into one snap plane
            unswept.add(name)
    return unswept, np.unique(planes)


def _swept_entities(mesh, shapes, footprint, parts, z_edges, size_z, names) -> np.ndarray:
    """int64 mesher volume per element: (PSLG face of its triangle, z band between conforming planes, membership of
    each region object holding an unswept primitive): the majority then squares faceted curved walls, while objects
    tagged per element keep their own tags."""
    triangles = np.asarray(parts['triangles'], dtype=np.int64)
    n_triangles = len(triangles)
    component = _pslg_faces(triangles, parts['constraint_edges'], parts['pml_faces'])
    layer, triangle = np.divmod(np.arange(mesh.n_elements, dtype=np.int64) // 3, n_triangles)
    unswept, planes = unswept_primitives(shapes, footprint, z_edges, size_z)
    band = np.searchsorted(planes, 0.5 * (z_edges[1:] + z_edges[:-1]))
    columns = [component[triangle], band[layer]]
    held = [name for name in names if unswept.intersection(primitive_names(name, shapes))]
    if held:
        inset = mesh.inset_centroids()
        columns += [contains_points_3d(name, shapes, *inset.T).astype(np.int64) for name in held]
    return _row_ids(columns)


def _row_ids(columns) -> np.ndarray:
    """int64 index of each row of the non-negative int64 columns among the distinct rows in lexicographic order (as
    np.unique(axis=0, return_inverse=True)): a mixed-radix key and a 1D unique while it fits in int64."""
    radices = [int(column.max()) + 1 if column.size else 1 for column in columns]
    if math.prod(radices) >= 2 ** 62:   # too many held objects: the row sort
        _, entity = np.unique(np.column_stack(columns), axis=0, return_inverse=True)
        return np.asarray(entity, dtype=np.int64).reshape(-1)
    key = np.zeros(len(columns[0]), dtype=np.int64)
    for column, radix in zip(columns, radices):
        key = key * radix + column
    _, entity = np.unique(key, return_inverse=True)
    return np.asarray(entity, dtype=np.int64).reshape(-1)


def _pslg_faces(triangles, constraint_edges, pml_faces) -> np.ndarray:
    """int64 per triangle: the connected region across non-constraint edges (a face of the PSLG); ring triangles
    (pml_faces != 0) each on their own."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n_triangles = len(triangles)
    n_points = int(triangles.max()) + 1
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(n_triangles, dtype=np.int64), 3)
    keys = edges[:, 0] * n_points + edges[:, 1]
    order = np.argsort(keys, kind='stable')
    sorted_keys = keys[order]
    shared = np.flatnonzero(sorted_keys[1:] == sorted_keys[:-1])
    first, second = owner[order[shared]], owner[order[shared + 1]]
    constraint = np.sort(np.asarray(constraint_edges, dtype=np.int64).reshape(-1, 2), axis=1)
    blocked = np.isin(sorted_keys[shared], constraint[:, 0] * n_points + constraint[:, 1])
    ring = np.asarray(pml_faces) != 0
    keep = ~blocked & ~ring[first] & ~ring[second]
    graph = coo_matrix((np.ones(int(keep.sum())), (first[keep], second[keep])), shape=(n_triangles, n_triangles))
    _, labels = connected_components(graph, directed=False)
    return np.asarray(labels, dtype=np.int64)


# ---- structured polar footprint (MeshSpec.polar_segments; fem.prism_layers.polar_footprint) ----
POLAR_GAP = 0.01   # x the inscribed radius: a centred circle closer to the window sides is no ring (tagged per element)


def polar_problem(sizing) -> str:
    """'' when a swept sizing fits the polar footprint, else the first problem (absorbing or periodic x / y faces,
    boundary_layers)."""
    ringed = [face for face in FACES if sizing.pml_widths.get(face)]
    if ringed:
        return (f"polar_segments: absorbing (PML) faces {', '.join(ringed)} do not fit the polar footprint (its outer "
                'ring ends on the window sides); give them a non-absorbing condition (z faces may absorb)')
    periodic = [axis for axis in sizing.periodic_axes if axis in ('x', 'y')]
    if periodic:
        return (f"polar_segments: periodic {' / '.join(periodic)} sides do not match on the polar footprint; use a "
                'periodic_condition sector about the axis on a script mesh, or polar_segments 0')
    if sizing.boundary_layers:
        return 'polar_segments: boundary_layers do not apply to the structured polar footprint; remove them'
    return ''


def polar_sizing(spec, parameters, shapes, sizing, segments, label):
    """The swept sizing with the structured polar footprint of MeshSpec.polar_segments (the TriangleSizing polar_*
    fields): the z axis through the window centre, polar_ring_radii and the primitives it does not follow; ValueError
    (label first) on a polar_problem or fewer than 3 segments."""
    segments = int(segments)
    if segments < 3:
        raise ValueError(f'{label}: polar_segments must be 0 (off) or >= 3, got {segments}')
    problem = polar_problem(sizing)
    if problem:
        raise ValueError(f'{label}: {problem}')
    size_x, size_y = (float(length) for length in domain_size(spec, parameters))
    centre = (0.5 * size_x, 0.5 * size_y)
    radii, unfollowed = polar_ring_radii(footprint_shapes(shapes), sizing, centre, segments)
    return replace(sizing, polar_segments=segments, polar_centre=centre, polar_radii=radii,
                   polar_radii_digest=hashlib.sha1(radii.tobytes()).hexdigest(), polar_unfollowed=unfollowed)


def _polar_slack(centre) -> float:
    """Plane tolerance [m] of the polar window (centre = its middle)."""
    return PLANE_TOLERANCE * 2.0 * max(centre)


def polar_circles(footprint, centre) -> dict:
    """{primitive name: radius [m]} of the footprint circles (circles / z cylinders) centred on the polar axis within
    the plane tolerance and smaller than (1 - POLAR_GAP) x the inscribed radius: the conforming rings."""
    slack, inner = _polar_slack(centre), min(centre)
    circles = {}
    for name, flat in footprint.outlined.items():
        if flat.kind != 'circle':
            continue
        values = flat.values
        radius = float(values['r'])
        if (math.hypot(values['cx'] - centre[0], values['cy'] - centre[1]) <= slack
                and slack < radius < (1.0 - POLAR_GAP) * inner):
            circles[name] = radius
    return circles


def polar_ring_radii(footprint, sizing, centre, segments) -> tuple:
    """(float64 ring radii [m] from 0, sorted tuple of the domain primitives the grid does not follow) of a polar
    footprint: a ring at every polar_circles radius, each annulus between them cut into equal rings no wider than its
    size (h_max, or the smallest object_sizes entry of an object whose footprint holds the annulus' mid radius at any
    of the segment angles), the last ring that size inside the inscribed radius (none when within half a size of the
    largest circle; half the inscribed radius in an empty window). Followed: those circles and rectangles covering the
    window footprint; the others (and the unswept primitives) are tagged per element."""
    slack, inner = _polar_slack(centre), min(centre)
    circles = polar_circles(footprint, centre)
    angles = (2.0 * math.pi / segments) * np.arange(segments)

    def size_at(radius):
        x, y = centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)
        size = float(sizing.h_max)
        for name, object_size in sizing.object_sizes.items():
            if object_size < size and name in footprint.sized and np.any(rasterize(name, footprint.sized, x, y, np)):
                size = float(object_size)
        return size

    radii = [0.0]
    for outer in sorted(circles.values()):
        lower = radii[-1]
        if outer - lower <= slack:   # equal radii (within the tolerance): one ring
            continue
        size = size_at(0.5 * (lower + outer))
        cells = max(1, math.ceil((outer - lower) / size - 1e-9))
        radii += np.linspace(lower, outer, cells + 1)[1:].tolist()
    lower = radii[-1]
    size = size_at(0.5 * (lower + inner))
    last = inner - size
    if last - lower > 0.5 * size:
        cells = max(1, math.ceil((last - lower) / size - 1e-9))
        radii += np.linspace(lower, last, cells + 1)[1:].tolist()
    elif lower == 0.0:
        radii.append(0.5 * inner)
    size_x, size_y = 2.0 * centre[0], 2.0 * centre[1]

    def covers_window(flat):   # corners in any order
        if flat.kind != 'rectangle':
            return False
        values = flat.values
        return (min(values['x0'], values['x1']) <= slack and min(values['y0'], values['y1']) <= slack
                and max(values['x0'], values['x1']) >= size_x - slack
                and max(values['y0'], values['y1']) >= size_y - slack)

    unfollowed = set(footprint.unswept) | {name for name, flat in footprint.outlined.items()
                                           if name not in circles and not covers_window(flat)}
    return np.asarray(radii, dtype=np.float64), tuple(sorted(unfollowed))


def polar_triangles(sizing, size_x, size_y) -> tuple:
    """fem.prism_layers.polar_footprint (points, triangles in arrow order, annulus) of a polar sizing with its box ring
    on the window sides (0, 0) - (size_x, size_y) [m]."""
    return polar_footprint(sizing.polar_radii, sizing.polar_segments, sizing.polar_centre,
                           box=(0.0, 0.0, float(size_x), float(size_y)))


def _polar_tetrahedra(spec, parameters, shapes, sizing, names, region_of, timings):
    """fem TetrahedronMesh of a polar sizing: polar_triangles extruded through sizing.layer_edges by
    fem.prism_layers.arrow_prism_mesh; entities by _polar_entities, regions = region_of at clamped centroids with the
    entity majority (as swept_tetrahedra)."""
    started = time.perf_counter()
    size_x, size_y = (float(length) for length in domain_size(spec, parameters))
    size_z = float(domain_size_z(spec, parameters))
    points_2d, triangles, annulus = polar_triangles(sizing, size_x, size_y)
    meshed = time.perf_counter()
    z_edges = np.asarray(sizing.layer_edges, dtype=np.float64)
    raw = arrow_prism_mesh(points_2d, triangles, z_edges, window=(0.0, 0.0, 0.0, size_x, size_y, size_z))
    split = time.perf_counter()
    raw = replace(raw, entities=_polar_entities(raw, shapes, sizing, annulus, z_edges, size_z, names))
    region = raw.by_entity_majority(region_of(raw.inset_centroids()))
    timings.update(footprint_triangles=meshed - started, prism_split=split - meshed,
                   region_tags=time.perf_counter() - split)
    return replace(raw, region=np.asarray(region, dtype=np.int32), region_names=tuple(names))


def _polar_entities(mesh, shapes, sizing, annulus, z_edges, size_z, names) -> np.ndarray:
    """int64 mesher volume per element of a polar mesh: (band between the polar_circles rings, the box ring its own;
    z band between conforming planes; membership of each region object holding an unfollowed or unswept primitive),
    as _swept_entities."""
    footprint = footprint_shapes(shapes)
    radii = np.asarray(sizing.polar_radii, dtype=np.float64)
    rings = np.unique(np.fromiter(polar_circles(footprint, sizing.polar_centre).values(), dtype=np.float64))
    middles = np.append(0.5 * (radii[1:] + radii[:-1]), np.inf)   # per annulus index, the box ring last
    band = np.searchsorted(rings, middles)[np.asarray(annulus, dtype=np.int64)]
    layer, triangle = np.divmod(np.arange(mesh.n_elements, dtype=np.int64) // 3, len(band))
    unswept, planes = unswept_primitives(shapes, footprint, z_edges, size_z)
    z_band = np.searchsorted(planes, 0.5 * (z_edges[1:] + z_edges[:-1]))
    columns = [band[triangle], z_band[layer]]
    loose = unswept | set(sizing.polar_unfollowed)
    held = [name for name in names if loose.intersection(primitive_names(name, shapes))]
    if held:
        inset = mesh.inset_centroids()
        columns += [contains_points_3d(name, shapes, *inset.T).astype(np.int64) for name in held]
    return _row_ids(columns)


def polar_estimate(spec, parameters, sizing) -> tuple:
    """swept_estimate's tuple of a polar sizing, exact: the footprint built (cheap: rings x segments), elements per
    raster pixel by triangle centroid x 3 per layer, the smallest size the shortest footprint edge or layer."""
    from .meshing import triangle_raster
    size_x, size_y = (float(length) for length in domain_size(spec, parameters))
    points, triangles, _ = polar_triangles(sizing, size_x, size_y)
    n_triangles, n_points = len(triangles), len(points)
    z_edges = np.asarray(sizing.layer_edges, dtype=np.float64)
    n_layers = len(z_edges) - 1
    counted = swept_counts(n_triangles, n_points, n_points + n_triangles - 1, n_layers)   # Euler of a disc
    corners = points[triangles]   # (t, 3, 2)
    shortest = float(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).min())
    centres, pixel_sides = triangle_raster(size_x, size_y)
    counts = (len(centres[0]), len(centres[1]))
    centroids = corners.mean(axis=1)
    cells = [np.clip((centroids[:, axis] / pixel_sides[axis]).astype(np.int64), 0, counts[axis] - 1)
             for axis in range(2)]
    per_pixel = np.bincount(cells[0] * counts[1] + cells[1], minlength=counts[0] * counts[1]).reshape(counts)
    elements = per_pixel.astype(np.float64)[:, :, None] * np.full(n_layers, 3.0)
    raster = [centres[0], centres[1], 0.5 * (z_edges[1:] + z_edges[:-1])]
    return (counted['elements'], counted['nodes'], counted['edges'], min(shortest, float(np.diff(z_edges).min())),
            raster, elements)


# ---- estimate (meshing._tetrahedron_estimate) ----
def swept_estimate(spec, parameters, shapes, sizing) -> tuple:
    """(n_elements, n_nodes, n_edges, smallest size [m], raster centres [x, y, z], elements per raster cell) of a swept
    mesh: footprint triangles by meshing.triangle_counts (as meshing._triangle_estimate, with the edge sizes), times
    3 per layer of sizing.layer_edges (exact); nodes / edges by fem.prism_layers.swept_counts from the disc Euler
    counts; elements spread over (pixel, layer). A polar sizing: polar_estimate (exact)."""
    if sizing.polar_segments:
        return polar_estimate(spec, parameters, sizing)
    from .meshing import (_thin_source_density, _thin_sources, boundary_layer_triangles, triangle_counts,
                          triangle_raster, triangle_size_field)
    size_x, size_y = (float(length) for length in domain_size(spec, parameters))
    footprint = footprint_shapes(shapes)
    triangle_sizing = footprint_sizing(sizing)
    centres, pixel_sides = triangle_raster(size_x, size_y)
    # objects thinner than a pixel (and points / axis lines) by their pixel means, as meshing._triangle_estimate
    thin = _thin_sources(triangle_sizing, footprint.sized, pixel_sides)
    raster_sizing = replace(triangle_sizing, object_sizes={name: size for name, size in
                                                           triangle_sizing.object_sizes.items() if name not in thin})
    size = _with_edge_sizes(triangle_size_field(raster_sizing, footprint.sized, *centres), sizing, footprint,
                            centres, pixel_sides)
    density = 4.0 / (math.sqrt(3.0) * size ** 2)
    if thin:
        density = np.maximum(density, _thin_source_density(triangle_sizing, thin, centres, pixel_sides))
    counted_2d = triangle_counts(density, pixel_sides, triangle_sizing.pml_widths, triangle_sizing.pml_layers)
    per_pixel, along, corner_columns = counted_2d['per_pixel'], counted_2d['along'], counted_2d['corner_columns']
    layer_triangles, thinnest = boundary_layer_triangles(triangle_sizing, footprint.outlined, (size_x, size_y))
    n_triangles = max(int(math.ceil(counted_2d['window'])) + counted_2d['ring'] + layer_triangles, 2)
    n_boundary = sum(along.values()) + 2 * corner_columns   # outer boundary edges (the ring keeps the side counts)
    n_points = (n_triangles + n_boundary) // 2 + 1          # Euler of a triangulated disc: n = (t + b) / 2 + 1
    n_edges = (3 * n_triangles + n_boundary) // 2
    z_edges = np.asarray(sizing.layer_edges, dtype=np.float64)
    n_layers = len(z_edges) - 1
    counted = swept_counts(n_triangles, n_points, n_edges, n_layers)
    smallest = float(min(size.min(), np.diff(z_edges).min(), thinnest,
                         *(thin_size for _, thin_size in thin.values())))
    window_triangles = max(float(per_pixel.sum()), 1e-300)
    elements = per_pixel[:, :, None] * np.full(n_layers, counted['elements'] / (window_triangles * n_layers))
    raster = [centres[0], centres[1], 0.5 * (z_edges[1:] + z_edges[:-1])]
    return counted['elements'], counted['nodes'], counted['edges'], smallest, raster, elements


def _with_edge_sizes(size, sizing, footprint, centres, pixel_sides) -> np.ndarray:
    """The raster size field with each edge-size object's primitive outlines as sources (footprint_size_field's twin:
    s + (growth - 1) x distance to the rasterised outline; one distance transform per edge size), floored at h_min."""
    if not sizing.edge_sizes:
        return size
    from scipy.ndimage import binary_erosion

    from .meshing import SizedUnions
    from .triangle_meshing import _primitives
    x_centres, y_centres = (np.asarray(axis_centres, dtype=np.float64) for axis_centres in centres)
    slope = sizing.growth - 1.0
    size = size.copy()

    def add_source(distance, edge_size):
        np.minimum(size, edge_size + slope * distance, out=size)

    outlines = SizedUnions(size.shape)
    for name, edge_size in sizing.edge_sizes.items():
        shape = footprint.sized.get(name)
        if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            continue
        for primitive in _primitives(name, footprint.sized):
            window, mask = rasterize_window(primitive.name, {primitive.name: primitive}, x_centres, y_centres, np)
            if mask.any():
                outlines.add(edge_size, window, mask & ~binary_erosion(mask))
    outlines.apply(add_source, pixel_sides)
    return np.maximum(size, sizing.h_min)
