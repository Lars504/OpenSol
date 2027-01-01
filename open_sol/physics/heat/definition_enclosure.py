"""Memory and time of surface-to-surface radiation before a build: the patches of the enclosure counted on the cells of
the mesh (or from its element sizes), then the arrays of surface_radiation.Enclosure."""
import math

import numpy as np

from ...core.constants import FREE_MESH_KINDS, TENSOR_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...core.time_estimate import TimeItem
from ...model.geometry import (domain_object_rasterizer, domain_size_z, expand_entities, perimeter_weights,
                               resolve_geometry)
from ...model.schema import resolve_values
from .nonlinear import KRYLOV_STEPS
from .surface_radiation import MAX_PATCHES, enclosure_build_ops, enclosure_memory

S2S_FEATURE = 'surface_to_surface_radiation'
_RASTER = {2: 512, 3: 96}     # cells along the longest side where a mesh has no cells of its own (gmsh, triangles)
_MOST_CELLS = 2 ** 21         # of a tensor mesh that are looked at; beyond: every second, third, ... along each axis
_GEOMETRY_ERRORS = (ValueError, KeyError, TypeError, ArithmeticError)   # reported by validate


def selection_mask(shapes, entities, x_centres, y_centres, z) -> np.ndarray:
    """bool (mx, my) mask of the domain objects of `entities` on cell centres (3D: their cross-section at z)."""
    mask = np.zeros((x_centres.size, y_centres.size), dtype=bool)
    if 'all' in entities:
        mask[...] = True
        return mask
    object_mask = domain_object_rasterizer(shapes, x_centres, y_centres, np, z)
    for entity in entities:
        try:
            window_mask = object_mask(entity)
        except (ValueError, KeyError, TypeError):   # a failed part of a composite: reported at the geometry
            continue
        if window_mask is not None:
            window, cropped = window_mask
            mask[window] |= cropped
    return mask


def _features(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == S2S_FEATURE]


def _shared_values(context, features) -> dict:
    physics_type = context.registry.physics_type(context.physics_spec.type)
    return resolve_values(physics_type.feature_type(S2S_FEATURE).params, features[0].params, context.parameters)


def _thinned(edges, step) -> np.ndarray:
    return edges if step == 1 else np.append(edges[:-1:step], edges[-1])


def _cells(mesh, dimensions) -> tuple:
    """(edges per axis of the cells the surfaces are drawn on, the cells of the mesh each of them stands for per
    axis; None where they are not the cells of the mesh)."""
    if mesh.kind == TENSOR_MESH:
        edges = [np.asarray(mesh.window_edges(axis), dtype=np.float64) for axis in 'xyz'[:dimensions]]
    elif dimensions == 3 and mesh.sizing.mesher == 'builtin' and len(mesh.sizing.axis_edges):
        edges = [np.asarray(axis, dtype=np.float64) for axis in mesh.sizing.axis_edges]
    else:
        sides = [mesh.extent[2 * axis + 1] - mesh.extent[2 * axis] for axis in range(dimensions)]
        pixel = max(sides) / _RASTER[dimensions]
        return [mesh.extent[2 * axis] + np.linspace(0.0, side, max(math.ceil(side / pixel - 1e-9), 1) + 1)
                for axis, side in enumerate(sides)], None
    step = max(math.ceil((math.prod(len(axis) - 1 for axis in edges) / _MOST_CELLS) ** (1.0 / dimensions)), 1)
    thinned = [_thinned(axis, step) for axis in edges]
    return thinned, [(len(axis) - 1) / (len(kept) - 1) for axis, kept in zip(edges, thinned)]


def radiating_patches(mesh, context, shapes=None) -> int:
    """Patches of the enclosure that the surface_to_surface_radiation features of a physics form: the faces
    between the radiating bodies and the medium on the cells of a tensor mesh or of builtin tetrahedra (two triangles
    each), as surface_radiation finds them; on other element meshes the size of these surfaces over
    that of an element there (2D without the steps of the raster)."""
    from ...model.meshing import raster_density, tetrahedron_element_density   # meshing imports the registry's users
    features = _features(context.physics_spec)
    spec, dimensions = context.spec, 3 if context.spec.is_3d else 2
    if shapes is None:
        shapes = resolve_geometry(spec, context.parameters, errors={})
    size_z = domain_size_z(spec, context.parameters) if dimensions == 3 else None
    edges, per_cell = _cells(mesh, dimensions)
    centres = [0.5 * (axis[1:] + axis[:-1]) for axis in edges]
    heights = centres[2] if dimensions == 3 else (None,)
    unions = [np.stack([selection_mask(shapes, entities, *centres[:2], z) for z in heights], axis=-1)
              for entities in (expand_entities(spec, feature.selection) for feature in features)]
    union = np.logical_or.reduce(unions)
    changes = [np.diff(union, axis=axis) for axis in range(dimensions)]   # faces between the bodies and the medium
    if per_cell is not None:
        whole = math.prod(per_cell)
        faces = sum(int(np.count_nonzero(change)) * whole / along for change, along in zip(changes, per_cell))
        return math.ceil(faces * (1 if mesh.kind == TENSOR_MESH else 2))
    widths = [np.diff(axis) for axis in edges]
    if dimensions == 2:
        density, _ = raster_density(mesh.sizing, shapes, centres, [float(axis[0]) for axis in widths])
        areas = np.multiply.outer(*widths)
        # the mesher's elements are smaller than the size field asks: by as much as it has more of them
        density = density * (int(mesh.n_elements) / float(np.sum(density * areas)))
        size = np.sqrt(4.0 / (math.sqrt(3.0) * density))
        padded = np.pad(union[..., 0], 1, mode='edge')   # the window edge is no patch: bodies there go on outside
        sides = [np.pad(axis, 1, mode='edge') for axis in widths]
        length = perimeter_weights(padded, *sides, np)[1:-1, 1:-1] * areas
        return math.ceil(float(np.sum(length / size)))
    density, _ = tetrahedron_element_density(mesh.sizing, shapes, centres, size_z)
    total = 0.0   # the steps of the raster stay in: at most 1.5 times the area of a sphere
    for axis, change in enumerate(changes):
        lower = tuple(slice(0, -1) if other == axis else slice(None) for other in range(3))
        area = math.prod(float(widths[other][0]) for other in range(3) if other != axis)
        total += area * float(np.sum(change * density[lower] ** (2.0 / 3.0)))
    return math.ceil(total * 4.0 / math.sqrt(3.0))


def enclosure_memory_estimate(values, n_selected_cells, mesh, context) -> MemoryEstimate:
    """A feature's share of the enclosure it forms with the others of its physics: the most surface_radiation.Enclosure
    holds while it is built, per patch its geometry (2D 9, 3D 18 float64) with the point, temperatures and coefficients
    of the Newton term and the Krylov basis, and the heat each solve of the exchange adds [float64 booked]."""
    dimensions = 3 if context.spec.is_3d else 2
    features = _features(context.physics_spec)
    try:
        patches = min(radiating_patches(mesh, context), MAX_PATCHES)   # above it the build refuses
    except _GEOMETRY_ERRORS:
        return MemoryEstimate()
    _, most = enclosure_memory(patches, dimensions, values['shadowing'], dimensions - 1)
    per_patch = ((9 if dimensions == 2 else 18) + 6 + min(KRYLOV_STEPS, patches) + 4) * FLOAT64_BYTES
    unknowns = (int(mesh.n_nodes + mesh.n_edges) if mesh.kind in FREE_MESH_KINDS else math.prod(mesh.window_axis_cells))
    loads = (('surface-to-surface radiation: heat of the exchange (4 vectors)', 4 * unknowns * FLOAT64_BYTES),)
    host = (('surface-to-surface radiation: view factors and radiosity (host, at the build)', most),
            ('surface-to-surface radiation: patches and Krylov vectors (host)', patches * per_patch))
    whole = (dict(host_items=host + loads) if mesh.kind in FREE_MESH_KINDS else dict(host_items=host, run_items=loads))
    return MemoryEstimate.from_items(**{group: tuple((label, math.ceil(size / len(features))) for label, size in items)
                                        for group, items in whole.items()})


def enclosure_time_items(mesh, context, shapes) -> list:
    """The build of the enclosure (view factors, obstruction rays, radiosity solve); [] without the feature."""
    features = _features(context.physics_spec)
    if not features:
        return []
    values = _shared_values(context, features)
    dimensions = 3 if context.spec.is_3d else 2
    try:
        patches = min(radiating_patches(mesh, context, shapes), MAX_PATCHES)
    except _GEOMETRY_ERRORS:
        return []
    ops = enclosure_build_ops(patches, dimensions, values['side'], values['shadowing'],
                              primitives_per_patch=2 if dimensions == 3 and mesh.kind == TENSOR_MESH else 1)
    return [TimeItem('surface-to-surface view factors and radiosity', 'enclosure', 1.0, 'guess', ops)]
