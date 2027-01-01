"""Element sizes as densities on a raster: the size field of a meshing.TriangleSizing / TetrahedronSizing at the points
of a uniform grid, and from it elements per area or volume. Read by the estimates of model.meshing and by physics
definitions that count the elements on a surface: nothing of the model runtime is imported here."""
import math
from dataclasses import replace

import numpy as np

from .geometry import bounding_box, contains_points_3d, point_z, rasterize_window, z_extent

# thin / point sources (_thin_source_density): the mesher builds the steep band beside a refined film finer still; their
# density above the h_max floor x this (built / estimate of selftest mesh_triangle_estimate thin_film: 49676 vs 3400 +
# 38666 band -> 1.2; the hirsch E5 film was counted ~0.87-0.89 x built without it)
TRIANGLE_BAND_FILL = 1.2
_TETRAHEDRON_SUBVOXEL_POINTS = 8   # midpoint samples of the signed distance across a voxel (its mean 1 / h^3)
SIZE_POINT_STEPS = 8            # MeshSpec.size_points sizes are rounded down to 2^(k / SIZE_POINT_STEPS)
_SUBPIXEL_VARIATION = 1.25      # estimate: raster pixels where size points vary h by more than this are sub-sampled,
_SUBPIXEL_SPACING = 0.5         # ... at this x the finest size there,
_MAX_SUBSAMPLES = 32            # ... at most this many samples per axis
_MAX_TOTAL_SUBSAMPLES = 8_000_000
_MAX_CURVATURE_SUBSAMPLES = 200_000   # the same for curved outlines alone (many of them: their errors average out)
_SUBSAMPLE_CHUNK = 1_000_000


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


def triangle_size_field(sizing, shapes, x_centres, y_centres) -> np.ndarray:
    """Target element size h [m] at the (nx, ny) points of 1D uniform centre arrays: min(h_max, object sizes inside /
    along / at their objects growing by (growth - 1) x distance outside, curvature_factor x radius near the outlines of
    circles that the raster resolves, sizing.size_points), floored at h_min (S7.5 2.2). The raster form of the estimate;
    the other curved outlines come in as size points (_curvature_points). Region and outline sources of one size share
    one distance transform of their union (sized_unions)."""
    from scipy.ndimage import binary_erosion
    x_centres = np.asarray(x_centres, dtype=np.float64)
    y_centres = np.asarray(y_centres, dtype=np.float64)
    x, y = np.meshgrid(x_centres, y_centres, indexing='ij')
    sampling = (float(x_centres[1] - x_centres[0]) if len(x_centres) > 1 else 1.0,
                float(y_centres[1] - y_centres[0]) if len(y_centres) > 1 else 1.0)
    slope = sizing.growth - 1.0
    size = np.full(x.shape, sizing.h_max)

    def add_source(distance, source_size):
        np.minimum(size, source_size + slope * distance, out=size)

    unions = SizedUnions(x.shape)
    for name, object_size in sizing.object_sizes.items():
        shape = shapes.get(name)
        if shape is None:
            continue
        values = shape.values
        if shape.kind == 'point':
            add_source(np.hypot(x - values['x'], y - values['y']), object_size)
        elif shape.kind == 'line':
            add_source(_segment_distance(x, y, values), object_size)
        else:
            window, mask = rasterize_window(name, shapes, x_centres, y_centres, np)
            if mask.any():
                unions.add(object_size, window, mask)
            else:   # no pixel centre inside (thinner than a pixel): a source at the distance to its bounding box
                x0, y0, x1, y1 = bounding_box(name, shapes)
                add_source(np.hypot(np.maximum(np.maximum(x0 - x, x - x1), 0.0),
                                    np.maximum(np.maximum(y0 - y, y - y1), 0.0)), object_size)
    for name, shape in shapes.items():
        if shape.kind != 'circle' or not max(sampling) <= sizing.curvature_factor * shape.values['r'] < sizing.h_max:
            continue
        radius = float(shape.values['r'])
        window, mask = rasterize_window(name, shapes, x_centres, y_centres, np)
        if mask.any():
            unions.add(sizing.curvature_factor * radius, window, mask & ~binary_erosion(mask))
    unions.apply(add_source, sampling)
    if len(sizing.size_points):
        point_sizes = size_point_function(sizing.size_points, sizing.growth, sizing.h_max)
        np.minimum(size, point_sizes(np.column_stack([x.ravel(), y.ravel()])).reshape(x.shape), out=size)
    return np.maximum(size, sizing.h_min)


def _curvature_points(sizing, shapes, pixel_sides) -> np.ndarray:
    """Float64 (n, 3) [x, y, h] size points of the curved outlines that triangle_size_field leaves out, by the mesher's
    own rule (SizeField.add_curve: the arcs of a rounded rectangle, an ellipse at its local radius; a spline has none:
    the mesher sees its chords), and of circles whose curvature size is below a pixel."""
    from ..fem.mesher import SizeField
    from .triangle_meshing import _shape_curves
    size_field = SizeField(sizing.h_max, sizing.growth, sizing.h_min)
    for shape in shapes.values():
        if shape.kind == 'circle' and max(pixel_sides) <= sizing.curvature_factor * shape.values['r']:
            continue
        for curve in _shape_curves(shape):
            size_field.add_curve(curve, sizing.curvature_factor, sizing.h_min)
    return quantised_size_points(size_field.source_points(), sizing.h_min)


def raster_density(sizing, shapes, centres, pixel_sides) -> tuple:
    """(4 / (sqrt(3) h^2) per raster pixel, smallest h [m]) of the 2D size field: object sizes (thin and point objects
    by their pixel means: _thin_source_density), curved outlines and size points."""
    thin = _thin_sources(sizing, shapes, pixel_sides)
    raster_sizing = replace(
        sizing, object_sizes={name: size for name, size in sizing.object_sizes.items() if name not in thin},
        size_points=np.concatenate([sizing.size_points, _curvature_points(sizing, shapes, pixel_sides)]))
    if len(raster_sizing.size_points):
        max_subsamples = _MAX_TOTAL_SUBSAMPLES if len(sizing.size_points) else _MAX_CURVATURE_SUBSAMPLES
        density, smallest = _size_point_density(raster_sizing, shapes, centres, pixel_sides, max_subsamples)
    else:
        size = triangle_size_field(raster_sizing, shapes, *centres)
        density, smallest = 4.0 / (math.sqrt(3.0) * size ** 2), float(size.min())
    if thin:
        density = np.maximum(density, _thin_source_density(sizing, thin, centres, pixel_sides))
        smallest = min(smallest, min(size for _, size in thin.values()))
    return density, smallest


class SizedUnions:
    """Distance sources grouped by size (S2): min over the sources of one size of s + g d_i = s + g d(their union), so
    each size needs one distance transform of the OR of its rasters (region masks or outlines), not one per source."""

    def __init__(self, shape):
        self.shape = tuple(shape)
        self.unions = {}

    def add(self, size, window, mask):
        """OR a cropped bool raster (window = one slice per axis) into its size's union; empty masks are skipped."""
        if not mask.any():
            return
        union = self.unions.get(float(size))
        if union is None:
            union = self.unions[float(size)] = np.zeros(self.shape, dtype=bool)
        union[tuple(window)] |= mask

    def apply(self, add_source, sampling):
        """add_source(distance to the union [m], size) once per size."""
        from scipy.ndimage import distance_transform_edt
        for size, union in self.unions.items():
            add_source(distance_transform_edt(~union, sampling=sampling), size)


def _segment_distance(x, y, values):
    """Distance of the points (x, y) to the segment (x0, y0)-(x1, y1) of a line object's values."""
    start_x, start_y, end_x, end_y = (values[key] for key in ('x0', 'y0', 'x1', 'y1'))
    along_x, along_y = end_x - start_x, end_y - start_y
    length_squared = along_x ** 2 + along_y ** 2
    fraction = (np.clip(((x - start_x) * along_x + (y - start_y) * along_y) / length_squared, 0.0, 1.0)
                if length_squared > 0.0 else np.zeros_like(x))
    return np.hypot(x - (start_x + fraction * along_x), y - (start_y + fraction * along_y))


def _thin_sources(sizing, shapes, pixel_sides) -> dict:
    """{name: ((x0, y0, x1, y1) bounding box [m], size [m])} of the refined objects a centre raster under-samples:
    points, axis-parallel lines and objects whose box is thinner than a pixel along x or y (size floored at h_min,
    capped at h_max)."""
    thin = {}
    for name, object_size in sizing.object_sizes.items():
        shape = shapes.get(name)
        if shape is None:
            continue
        box = bounding_box(name, shapes)
        if shape.kind == 'line':
            if box[2] > box[0] and box[3] > box[1]:   # a slanted line keeps its exact segment distance
                continue
        elif shape.kind != 'point' and box[2] - box[0] >= pixel_sides[0] and box[3] - box[1] >= pixel_sides[1]:
            continue
        thin[name] = (tuple(float(value) for value in box),
                      min(max(float(object_size), sizing.h_min), sizing.h_max))
    return thin


def _thin_source_density(sizing, thin, centres, pixel_sides) -> np.ndarray:
    """(nx, ny) density 4 / (sqrt(3) h^2) of the _thin_sources, each alone (h = min(h_max, size + (growth - 1) d), d the
    distance to its box), the max over them: sampled at the pixel centres, then a box thin along one axis takes the
    exact mean across each pixel along that axis (x its overlap with the long extent), and a point (or a box thin both
    ways) the mean over the disk of the pixel's area in the pixel that holds it; the part above 1 / h_max^2 x
    TRIANGLE_BAND_FILL. The band within a pixel of a film holds most of its elements (~ 1 / ((growth - 1) size) per side
    and unit length), which a centre sample misses."""
    x_centres, y_centres = (np.asarray(values, dtype=np.float64) for values in centres)
    pixel_x, pixel_y = pixel_sides
    slope, h_max = sizing.growth - 1.0, sizing.h_max
    density = np.zeros((x_centres.size, y_centres.size))
    for (x0, y0, x1, y1), size in thin.values():
        distance_x = np.maximum(np.maximum(x0 - x_centres, x_centres - x1), 0.0)
        distance_y = np.maximum(np.maximum(y0 - y_centres, y_centres - y1), 0.0)
        source = 1.0 / np.minimum(size + slope * np.hypot(distance_x[:, None], distance_y[None, :]), h_max) ** 2
        thin_x, thin_y = x1 - x0 < pixel_x, y1 - y0 < pixel_y
        if thin_x and thin_y:
            i = min(max(int(0.5 * (x0 + x1) / pixel_x), 0), x_centres.size - 1)
            j = min(max(int(0.5 * (y0 + y1) / pixel_y), 0), y_centres.size - 1)
            radius = math.sqrt(pixel_x * pixel_y / math.pi)
            source[i, j] = max(source[i, j], _disk_mean(size, slope, h_max, radius))
        elif thin_y:
            across = _band_mean(y0, y1, y_centres - 0.5 * pixel_y, y_centres + 0.5 * pixel_y, size, slope, h_max)
            along = np.clip(np.minimum(x_centres + 0.5 * pixel_x, x1) - np.maximum(x_centres - 0.5 * pixel_x, x0),
                            0.0, None) / pixel_x
            source = np.maximum(source, along[:, None] * across[None, :])
        else:
            across = _band_mean(x0, x1, x_centres - 0.5 * pixel_x, x_centres + 0.5 * pixel_x, size, slope, h_max)
            along = np.clip(np.minimum(y_centres + 0.5 * pixel_y, y1) - np.maximum(y_centres - 0.5 * pixel_y, y0),
                            0.0, None) / pixel_y
            source = np.maximum(source, across[:, None] * along[None, :])
        np.maximum(density, source, out=density)
    floor = 1.0 / h_max ** 2
    return 4.0 / math.sqrt(3.0) * (floor + TRIANGLE_BAND_FILL * np.maximum(density - floor, 0.0))


def _growth_integral(near, far, size, slope, h_max):
    """int_near^far dd / min(h_max, size + slope d)^2 for 0 <= near <= far (arrays) [1/m]."""
    cap = max(h_max - size, 0.0) / slope
    low, high = np.minimum(near, cap), np.minimum(far, cap)
    graded = (1.0 / (size + slope * low) - 1.0 / (size + slope * high)) / slope
    return graded + (np.maximum(far, cap) - np.maximum(near, cap)) / h_max ** 2


def _band_mean(low_edge, high_edge, pixel_low, pixel_high, size, slope, h_max):
    """Mean of 1 / h^2 over each pixel interval [pixel_low, pixel_high] (arrays) across a band source [low_edge,
    high_edge]: size inside, size + slope d outside (capped at h_max)."""
    inside = np.clip(np.minimum(pixel_high, high_edge) - np.maximum(pixel_low, low_edge), 0.0, None) / size ** 2
    below = _growth_integral(np.clip(low_edge - pixel_high, 0.0, None), np.clip(low_edge - pixel_low, 0.0, None),
                             size, slope, h_max)
    above = _growth_integral(np.clip(pixel_low - high_edge, 0.0, None), np.clip(pixel_high - high_edge, 0.0, None),
                             size, slope, h_max)
    return (inside + below + above) / (pixel_high - pixel_low)


def _disk_mean(size, slope, h_max, radius) -> float:
    """Mean of 1 / h^2 over the disk of `radius` around a point source (h = min(h_max, size + slope r))."""
    graded_radius = min(radius, max(h_max - size, 0.0) / slope)
    ratio = (size + slope * graded_radius) / size
    graded = (math.log(ratio) + 1.0 / ratio - 1.0) / slope ** 2
    flat = (radius ** 2 - graded_radius ** 2) / (2.0 * h_max ** 2)
    return 2.0 * (graded + flat) / radius ** 2


def _size_point_density(sizing, shapes, centres, pixel_sides, max_subsamples=_MAX_TOTAL_SUBSAMPLES) -> tuple:
    """(4 / (sqrt(3) h^2) per raster pixel, smallest h) with size points: the pixel-centre value, averaged over s x s
    sub-samples in pixels where the size points set h and may vary it by more than _SUBPIXEL_VARIATION inside the
    pixel (the object part of the field taken at the pixel centre), so adapted sizes below the raster are counted."""
    base = triangle_size_field(replace(sizing, size_points=np.zeros((0, 3))), shapes, *centres).ravel()
    x, y = np.meshgrid(*centres, indexing='ij')
    flat = np.column_stack([x.ravel(), y.ravel()])
    point_sizes = size_point_function(sizing.size_points, sizing.growth, sizing.h_max)
    at_centres = point_sizes(flat)
    size = np.maximum(np.minimum(base, at_centres), sizing.h_min)
    density = 4.0 / (math.sqrt(3.0) * size ** 2)
    smallest = float(size.min())
    finest = np.maximum(at_centres - (sizing.growth - 1.0) * 0.5 * math.hypot(*pixel_sides), sizing.h_min)
    flagged = np.flatnonzero((at_centres < base) & (at_centres > _SUBPIXEL_VARIATION * finest))
    if flagged.size:
        samples = np.clip(np.ceil(max(pixel_sides) / (_SUBPIXEL_SPACING * finest[flagged])), 2, _MAX_SUBSAMPLES)
        total = float(np.sum(samples ** 2))
        if total > max_subsamples:
            samples = np.maximum(np.floor(samples * math.sqrt(max_subsamples / total)), 2)
        samples = samples.astype(np.int64)
        for count in np.unique(samples):
            group = flagged[samples == count]
            fractions = (np.arange(count) + 0.5) / count - 0.5
            offset_x, offset_y = np.meshgrid(fractions * pixel_sides[0], fractions * pixel_sides[1], indexing='ij')
            offsets = np.column_stack([offset_x.ravel(), offset_y.ravel()])
            per_chunk = max(1, _SUBSAMPLE_CHUNK // len(offsets))
            for start in range(0, group.size, per_chunk):
                rows = group[start:start + per_chunk]
                sub = point_sizes((flat[rows][:, None, :] + offsets[None]).reshape(-1, 2)).reshape(len(rows), -1)
                sizes = np.maximum(np.minimum(sub, base[rows, None]), sizing.h_min)
                density[rows] = np.mean(4.0 / (math.sqrt(3.0) * sizes ** 2), axis=1)
                smallest = min(smallest, float(sizes.min()))
    return density.reshape(x.shape), smallest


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
