"""Element sizes as densities on a raster: the size field of a meshing.TriangleSizing / TetrahedronSizing at the points
of a uniform grid, and from it elements per area or volume. Read by the estimates of model.meshing and by physics
definitions that count the elements on a surface: nothing of the model runtime is imported here."""
import copy
import math

import numpy as np

from .geometry import bounding_box, contains_points_3d, point_z, z_extent

_TETRAHEDRON_SUBVOXEL_POINTS = 8   # midpoint samples of the signed distance across a voxel (its mean 1 / h^3)
SIZE_POINT_STEPS = 8            # MeshSpec.size_points sizes are rounded down to 2^(k / SIZE_POINT_STEPS)
_CELL_VARIATION = 1.25          # a raster cell is split while the size may vary by more than this from its centre
_MAX_CELLS = 2_000_000          # ... and while there are at most this many cells
_QUARTERS = 0.5 * np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])   # their centres / their sides


def quantised_size_points(entries, h_min, dimensions=2) -> np.ndarray:
    """Float64 (n, dimensions + 1) [x, y(, z), h] of size_point_values rows, h rounded down to SIZE_POINT_STEPS per
    octave and floored at h_min."""
    points = np.asarray(entries, dtype=np.float64).reshape(-1, dimensions + 1).copy()
    if len(points):
        steps = np.floor(SIZE_POINT_STEPS * np.log2(points[:, -1]) + 1e-9) / SIZE_POINT_STEPS
        points[:, -1] = np.maximum(2.0 ** steps, h_min)
    return points


def size_point_function(size_points, growth, h_max):
    """Callable points (n, d) -> min(h_max, min over size points of h + (growth - 1) x distance) [m] of (n, d + 1)
    [x, y(, z), h] size points (d = 2 or 3): one KD-tree per distinct size (quantised_size_points keeps them few); the
    fem SizeField of the mesher and gmsh3d's Ball fields add the same sources."""
    from scipy.spatial import cKDTree
    size_points = np.asarray(size_points, dtype=np.float64)
    size_points = size_points.reshape(-1, size_points.shape[-1] if size_points.ndim == 2 else 3)
    dimensions = size_points.shape[1] - 1
    slope = float(growth) - 1.0
    trees = [(float(size), cKDTree(size_points[size_points[:, -1] == size, :-1]))
             for size in np.unique(size_points[:, -1]) if size < h_max]

    def sizes(points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, dimensions)
        result = np.full(len(points), float(h_max))
        for size, tree in trees:   # ascending sizes: a source lowers only points still above its size
            active = np.flatnonzero(result > size)
            distance, _ = tree.query(points[active], distance_upper_bound=(h_max - size) / slope)
            result[active] = np.minimum(result[active], size + slope * distance)
        return result
    return sizes


def raster_density(sizing, shapes, centres, pixel_sides, size_field=None) -> tuple:
    """(mean of 4 / (sqrt(3) h^2) over each pixel of the raster of two 1D centre arrays, smallest h [m]) of the
    mesher's own size field (size_field; None: triangle_meshing.mesher_size_field of sizing and shapes). A pixel is split
    into quarters, each again, until the size is nearly constant in every cell, so films, gaps and points far thinner
    than a pixel count in full. The elements grow no faster than FEATURE_GROWTH whatever growth is asked for."""
    from .narrow_features import FEATURE_GROWTH
    from .triangle_meshing import mesher_size_field
    size_field = copy.copy(mesher_size_field(sizing, shapes) if size_field is None else size_field)
    size_field.growth = min(size_field.growth, 1.0 + FEATURE_GROWTH)
    counts = tuple(len(axis_centres) for axis_centres in centres)
    points = np.stack(np.meshgrid(*centres, indexing='ij'), axis=-1).reshape(-1, 2)
    sides = np.array(pixel_sides, dtype=np.float64)
    pixel, share = np.arange(len(points)), 1.0   # the pixel of each cell; a cell's part of its pixel
    size = size_field(points)
    mean, smallest, n_cells = np.zeros(len(points)), float(size.min()), len(points)
    parent = None
    while True:
        # the size changes by at most growth - 1 per length: from the centre to a corner
        reach = (size_field.growth - 1.0) * 0.5 * float(np.hypot(*sides))
        split = size > _CELL_VARIATION * (size - reach)
        if parent is not None:   # four equal quarters as large as their whole: a region of one size
            split &= ~np.repeat((size == parent).reshape(-1, 4).all(axis=1), 4)
        split = np.flatnonzero(split)
        room = (_MAX_CELLS - n_cells) // 3
        if len(split) > room:   # the finest ones first
            split = np.sort(split[np.argsort(size[split], kind='stable')[:max(room, 0)]])
        whole = np.ones(len(size), dtype=bool)
        whole[split] = False
        mean += np.bincount(pixel[whole], weights=share / size[whole] ** 2, minlength=len(mean))
        if not len(split):
            break
        sides, share, n_cells = 0.5 * sides, 0.25 * share, n_cells + 3 * len(split)
        points = (points[split][:, None, :] + _QUARTERS * sides).reshape(-1, 2)
        pixel, parent = np.repeat(pixel[split], 4), np.repeat(size[split], 4)
        size = size_field(points)
        smallest = min(smallest, float(size.min()))
    # a cell's centre lies beside the source, not on it: the size of the source that the smallest one comes from
    sources = [size for size in size_field.sizes() if smallest / _CELL_VARIATION <= size <= smallest]
    return 4.0 / math.sqrt(3.0) * mean.reshape(counts), min(sources, default=smallest)


def _segment_distance(x, y, values):
    """Distance of the points (x, y) to the segment (x0, y0)-(x1, y1) of a line object's values."""
    start_x, start_y, end_x, end_y = (values[key] for key in ('x0', 'y0', 'x1', 'y1'))
    along_x, along_y = end_x - start_x, end_y - start_y
    length_squared = along_x ** 2 + along_y ** 2
    fraction = (np.clip(((x - start_x) * along_x + (y - start_y) * along_y) / length_squared, 0.0, 1.0)
                if length_squared > 0.0 else np.zeros_like(x))
    return np.hypot(x - (start_x + fraction * along_x), y - (start_y + fraction * along_y))


def tetrahedron_element_density(sizing, shapes, centres, size_z, solids=(), surfaces=()) -> tuple:
    """(mean 1 / h^3 per voxel (nx, ny, nz), smallest h [m]) of the target element size on the raster of three 1D
    uniform centre arrays: h = min(h_max, object sizes in / along / at their objects growing by (growth - 1) x distance,
    the edge_size of gmsh3d solids at their edges, sizing.face_sizes within their band, sizing.size_points
    [x, y, z, h], the gmsh3d SizedRegion surfaces (SizedRegion.surface_distance, the analytic twin of the gmsh
    sized_surfaces): the twins of gmsh3d's fields), floored at h_min. Objects of one size share one distance transform
    of their union (min over them of s + g d_i = s + g d(union)); each voxel averages h^-3 of its winning source along
    that source's signed distance over +- half a voxel (the centre value overcounts objects thinner than a voxel)."""
    from scipy.ndimage import distance_transform_edt
    centres = [np.asarray(axis_centres, dtype=np.float64) for axis_centres in centres]
    shape = tuple(len(axis_centres) for axis_centres in centres)
    sampling = tuple(float(axis_centres[1] - axis_centres[0]) if len(axis_centres) > 1 else 1.0
                     for axis_centres in centres)
    half_voxel = 0.5 * min(step for step, count in zip(sampling, shape) if count > 1) if max(shape) > 1 else 0.0
    slope = sizing.growth - 1.0
    centre_size = np.full(shape, sizing.h_max)   # h at the voxel centre (of the winning source)
    source_size = np.full(shape, sizing.h_max)   # the winning source's own size s
    signed = np.zeros(shape)                     # its signed distance [m] (inside < 0)
    grids = []

    def coordinates():
        if not grids:
            grids.extend(np.meshgrid(*centres, indexing='ij'))
        return grids

    def add_source(distance, size):
        at_centre = size + slope * np.maximum(distance, 0.0)
        wins = at_centre < centre_size
        centre_size[wins] = at_centre[wins]
        source_size[wins] = size
        signed[wins] = distance[wins]

    def union_mask(names):
        """(bool raster of the objects' union, names covering no voxel centre)."""
        union, tiny = np.zeros(shape, dtype=bool), []
        for name in names:
            block = object_block(name, shapes, centres)
            mask = None if block is None else block_mask(name, shapes, centres, block)
            if mask is None or not mask.any():
                tiny.append(name)
            else:
                union[block] |= mask
        return union, tiny

    groups = {}
    for name, object_size in sizing.object_sizes.items():
        shape_of = shapes.get(name)
        if shape_of is None:
            continue
        values = shape_of.values
        x, y, z = coordinates() if shape_of.kind in ('point', 'line') else (None, None, None)
        if shape_of.kind == 'point':
            add_source(np.sqrt((x - values['x']) ** 2 + (y - values['y']) ** 2 + (z - point_z(values, size_z)) ** 2),
                       object_size)
        elif shape_of.kind == 'line':
            add_source(np.hypot(_segment_distance(x, y, values), z - point_z(values, size_z)), object_size)
        else:
            groups.setdefault(float(object_size), []).append(name)
    for object_size, names in groups.items():
        union, tiny = union_mask(names)
        if union.all():   # no voxel outside: no distance transform
            add_source(np.full(shape, -np.inf), object_size)
        elif union.any():   # voxel-centre distances shifted by half a voxel to the surface between them
            outside = distance_transform_edt(~union, sampling=sampling) - half_voxel
            depth = distance_transform_edt(union, sampling=sampling) - half_voxel
            add_source(np.where(union, -depth, outside), object_size)
            del outside, depth
        for name in tiny:   # thinner than a voxel: the distance to its box
            x0, y0, x1, y1 = bounding_box(name, shapes)
            z_lo, z_hi = (min(max(value, 0.0), size_z) for value in z_extent(name, shapes))
            squares = [np.maximum(np.maximum(low - axis_centres, axis_centres - high), 0.0) ** 2
                       for axis_centres, low, high in zip(centres, (x0, y0, z_lo), (x1, y1, z_hi))]
            add_source(np.sqrt(squares[0][:, None, None] + squares[1][:, None] + squares[2]), object_size)
    for solid in solids:
        if 0.0 < solid.edge_size < sizing.h_max:
            add_source(solid.edge_distance(np.stack(coordinates(), axis=-1)), solid.edge_size)
    for surface in surfaces:   # unsigned: the size holds on the surface, growing to both sides
        if 0.0 < surface.size < sizing.h_max:
            add_source(surface.surface_distance(np.stack(coordinates(), axis=-1)), surface.size)
    if sizing.face_sizes or len(sizing.size_points):   # the gmsh MathEval / Ball fields of gmsh3d (G1 twin)
        points = np.stack(coordinates(), axis=-1)
        for face in sizing.face_sizes:   # signed against the band: inside it the face size holds
            add_source(face.face_distance(points) - face.distance, face.size)
        if len(sizing.size_points):
            from scipy.spatial import cKDTree
            size_points = np.asarray(sizing.size_points, dtype=np.float64).reshape(-1, 4)
            flat = points.reshape(-1, 3)
            for size in np.unique(size_points[:, 3]):
                if size >= sizing.h_max:
                    continue
                distance, _ = cKDTree(size_points[size_points[:, 3] == size, :3]).query(
                    flat, distance_upper_bound=(sizing.h_max - size) / slope)
                add_source(distance.reshape(shape), float(size))
        del points
    density = np.zeros(shape)
    smallest = sizing.h_max
    for fraction in (np.arange(_TETRAHEDRON_SUBVOXEL_POINTS) + 0.5) / _TETRAHEDRON_SUBVOXEL_POINTS:
        size = np.clip(source_size + slope * np.maximum(signed + (2.0 * fraction - 1.0) * half_voxel, 0.0),
                       sizing.h_min, sizing.h_max)
        density += size ** -3.0
        smallest = min(smallest, float(size.min()))
    density /= _TETRAHEDRON_SUBVOXEL_POINTS
    return density, smallest


def object_block(name, shapes, centres):
    """Raster index slices (x, y, z) of a geometry object's bounding box on 1D sorted centre arrays (open ends
    unbounded), None when it holds no centre."""
    x0, y0, x1, y1 = bounding_box(name, shapes)
    z0, z1 = z_extent(name, shapes)
    block = []
    for axis_centres, low, high in zip(centres, (x0, y0, z0), (x1, y1, z1)):
        start = int(np.searchsorted(axis_centres, low, side='left'))
        stop = int(np.searchsorted(axis_centres, high, side='right'))
        if stop <= start:
            return None
        block.append(slice(start, stop))
    return tuple(block)


def block_mask(name, shapes, centres, block):
    """Bool raster block of geometry.contains_points_3d at the centres of an object_block."""
    grids = np.meshgrid(*(axis_centres[part] for axis_centres, part in zip(centres, block)), indexing='ij')
    return contains_points_3d(name, shapes, *(grid.ravel() for grid in grids)).reshape(grids[0].shape)
