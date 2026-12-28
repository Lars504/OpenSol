"""Subpixel smoothing geometry, computed once at build: supersampled rasters of the cells that an outline may cross
(edge_cells; every other cell takes one value) give every E_z cell / E_x (hi-y) face / E_y (hi-x) face whose averaging
volume two materials share its fill fraction, normal and two representative cells (core.interface_geometry); 3D
(em_fdtd_3d): that in-plane geometry per run of equal cross-sections plus sampled horizontal interfaces, on request also
the interface cells with their full normal (sampled in all three directions); plus the CPU memory and time estimates. Backend
neutral: arrays on the module of the build's coarse index / the Domain (cupy on 'gpu', numpy on 'cpu'). On a 2D polar
(r, phi) Domain the samples are painted at their drawn positions, and areas and normals are those of the drawing plane
(n_x radial, n_y angular at the location: the axes of the E components there)."""
import math
from types import SimpleNamespace

import numpy as np

from ..core import build_progress
from ..core.backend import array_module_of, to_host
from ..core.interface_geometry import (BYTES_PER_INTERFACE_CELL_3D, BYTES_PER_LOCATION, BYTES_PER_LOCATION_3D,
                                       InterfaceCells3D, InterfaceGeometry, InterfaceGeometry3D, InterfaceSet,
                                       InterfaceSet3D)
from ..core.memory_estimate import FLOAT32_BYTES, MemoryEstimate
from ..core.metric import to_cartesian
from ..core.time_estimate import HostStream, TimeEstimate, TimeItem
from .edge_cells import CellPainter, SampledCells, outline_objects
from .geometry import (GEOMETRY_KINDS, _mapped_section_mask, bounding_box, cross_section_key, cross_section_runs,
                       domain_object_boxes, domain_object_rasterizer, expand_entities, paint_material_index, z_extent)
from .schema import interface_cells_physics, solver_backend, subpixel_smoothing_physics

# Two rasters per build, (samples per cell along x, along y): fine along one axis, midpoint columns along the other, so
# an edge whose normal lies near the fine axis is located to 1 / (2 x fine) of a cell (a square s x s raster leaves
# axis-parallel edges quantised to 1 / s). Each location takes the raster whose fine axis is nearer its normal.
SAMPLES_FINE = 64
SAMPLES_COARSE = 4
RASTERS = ((SAMPLES_FINE, SAMPLES_COARSE), (SAMPLES_COARSE, SAMPLES_FINE))   # even: dual volumes are two half cells
STRIP_SAMPLES = 1 << 24        # int16 fine samples of crossed cells held at once: one x strip of the grid
PAINT_SAMPLES = 1 << 20        # samples tested at once
_COLUMN_SAMPLES = 1 << 22      # 3D: samples of the search for mixed cells painted at once (_CellSampler._mixed)
LOCATION_CHUNK = 512           # interface locations per gather batch (normal windows of 9 x 256 samples each)
_HALO_CELLS = 2                # strip halo along x (its cells are painted twice): hi-x dual volumes, normal windows
_PAINTED_KEPT = 4               # 3D: coarse (nx, ny) int16 cross-section images kept by key (2 per plain boundary)
_NORMAL_RADIUS_CELLS = 1.0     # normal: first moment of the dominant material, radial weight (1 - r^2 / R^2)+
_DEGENERATE_MOMENT = 1e-3      # |moment| below this x the window's |r| moment: normal undefined, n_d^2 = 1/2
_BUFFER_BYTES_PER_LOCATION = 4 * FLOAT32_BYTES   # physics/em/subpixel_smoothing buffers per location of a used kind
# painting: float64 x, y of the samples (polar: drawn), their copies in the order of y, that int64 order, the pairs of
# an edge and a sample with their crossings, bool masks
_PAINT_BYTES_PER_SAMPLE = 64
_STRIP_BYTES_PER_CELL = 18     # int16 material and int32 tile row of every cell (and of a strip), 4 int16 extremes
_CHUNK_BYTES_PER_SAMPLE = 40   # normal window: int16 values, bool masks, float32 areas, float64 radii
_POLAR_CHUNK_BYTES_PER_SAMPLE = 72   # polar: float64 x, y offsets of every sample too, not of the two axes
# host-stream equivalent bytes of the whole geometry (compute bound), cpu backend, measured on one x86 core: per crossed
# cell of a plane 5.4e6 to 1.0e7 (disk, rods, polygons, polar rings; 200^2 to 600^2 cells); 3D per location 1e5 (holes
# in a slab: every layer alike) to 3e6 (sphere, sloped sides)
_HOST_BYTES_PER_CROSSED_CELL = 8e6
_HOST_BYTES_PER_LOCATION_3D = 1e6
_SET_FIELDS = {'location': 'int64', 'cell_a': 'int32', 'cell_b': 'int32', 'fill': 'float32',
               'normal_square': 'float32', 'upper_cell': 'int32', 'lower_share': 'float32', 'upper_share': 'float32'}
# Candidate representative cells per kind: (di, dj) from the location's lower cell, and the centre offset in cells.
_CANDIDATES = {
    'cells': [((di, dj), (di, dj)) for di in (0, -1, 1) for dj in (0, -1, 1)],
    'faces_y': [((di, dj), (di, dj - 0.5)) for di in (0, -1, 1) for dj in (0, 1, -1, 2)],
    'faces_x': [((di, dj), (di - 0.5, dj)) for di in (0, 1, -1, 2) for dj in (0, -1, 1)],
}
# Slots of the candidates in a location's flat 4 x 4 coarse neighbourhood (cells -1 .. 2 from its lower cell).
_NEAR_SLOTS = {kind: np.array([(di + 1) * 4 + dj + 1 for (di, dj), _ in offsets], dtype=np.int64)
               for kind, offsets in _CANDIDATES.items()}


def interface_geometry(ctx, cells=False):
    """InterfaceGeometry of a 2D BuildContext after its static materials (the materials' expanded selections painted
    supersampled (fill, normal) and at the build's cell centres (representative cells)); InterfaceGeometry3D in 3D,
    cells=True with its interface cells (InterfaceCells3D, full normals)."""
    expanded = [ctx.selection(material.selection, 'domain').entities for material in ctx.spec.materials]
    if getattr(ctx.domain, 'dimensions', 2) == 3:
        return build_interface_geometry_3d(ctx.domain, ctx.resolved_geometry, expanded, cells=cells)
    if cells:
        raise ValueError('interface_geometry(cells=True): interface cells with a full normal exist in 3D only')
    grid = ctx.domain.grid
    coarse_index = paint_material_index(expanded, ctx.object_window_mask, (grid.nx, grid.ny), ctx.domain.xp)
    return build_section_geometries(ctx.domain, ctx.resolved_geometry, expanded, [(None, coarse_index)],
                                    report=build_progress.report)[0]


def build_interface_geometry(domain, shapes, expanded_selections, coarse_index, rasters=RASTERS, z=None):
    """InterfaceGeometry of a 2D Domain from resolved shapes, the materials' expanded selections and the int16 (nx, ny)
    paint_material_index of the build (1 + winning material, 0 none; its array module is the result's); rasters =
    ((sx, sy), ...) even counts; z = the height of a 3D cross-section (None: 2D)."""
    return build_section_geometries(domain, shapes, expanded_selections, [(z, coarse_index)], rasters)[0]


def build_section_geometries(domain, shapes, expanded_selections, sections, rasters=RASTERS, report=None) -> list:
    """[InterfaceGeometry] of cross-sections [(z, int16 coarse index)] of one plane (build_interface_geometry each):
    every section's locations of one kind and raster share the gather batches (3D one-layer runs hold few each).
    report(fraction): called after each strip."""
    from ..physics.em.yee_grid import face_shares, grid_cell_widths
    xp = array_module_of(sections[0][1])
    nx, ny = domain.grid.nx, domain.grid.ny
    config = domain.boundary_config
    periodic = (bool(getattr(config, 'periodic_x', False)), bool(getattr(config, 'periodic_y', False)))
    x_edges, y_edges = domain.cell_edges()
    window_x, window_y = domain.physical_window()
    yee_dx, yee_dy = grid_cell_widths(domain.grid)
    shares = {'faces_y': tuple(xp.asarray(share) for share in face_shares(yee_dy, periodic[1], np.float32)),
              'faces_x': tuple(xp.asarray(share) for share in face_shares(yee_dx, periodic[0], np.float32))}
    coordinates = getattr(domain, 'coordinates', None)   # none on a _PlaneView
    polar = coordinates if coordinates is not None and coordinates.polar else None
    contexts = []
    for sx, sy in rasters:
        if min(sx, sy) < 2 or sx % 2 or sy % 2:
            raise ValueError(f'raster samples per cell must be even integers >= 2, got {(sx, sy)!r}')
        contexts.append(_RasterContext(xp, (sx, sy), (nx, ny), periodic, _FineAxis(x_edges, window_x, sx, periodic[0]),
                                       _FineAxis(y_edges, window_y, sy, periodic[1]), shares, 0 if sx >= sy else 1,
                                       polar))
    sampled = SampledCells(*(_sample_boxes([getattr(context, axis) for context in contexts])
                             for axis in ('fine_x', 'fine_y')), (window_x, window_y), polar)
    outlines = _outlined_names(expanded_selections, shapes)
    one_sample = tuple(axis.coordinates[axis.samples // 2::axis.samples][_window_cells(axis_cells, window)]
                       for axis, axis_cells, window in ((contexts[0].fine_x, nx, window_x),
                                                        (contexts[0].fine_y, ny, window_y)))
    batches = [{kind: _Batch(context, kind, LOCATION_CHUNK) for kind in _CANDIDATES} for context in contexts]
    for section, (z, coarse_index) in enumerate(sections):
        crossed = sampled.crossed(outlines, shapes, z)
        painter = CellPainter(expanded_selections, shapes, crossed, xp, z)
        cells = np.unique(np.concatenate([np.zeros(0, dtype=np.int64), *crossed.values()]))
        materials = _paint(xp, expanded_selections, shapes, *one_sample, z, polar)
        for raster, (context, kinds) in enumerate(zip(contexts, batches)):
            for i_start, i_stop in _strips(cells, (nx, ny), context.samples):
                strip = _Strip(context, painter, cells, materials, i_start, i_stop, coarse_index, section)
                for batch in kinds.values():
                    strip.gather(batch)
                del strip
                if report is not None:
                    done = np.searchsorted(cells, i_stop * ny) / max(cells.size, 1)
                    report((section + (raster + done) / len(contexts)) / len(sections))
        del crossed, painter, materials
    for kinds in batches:
        for batch in kinds.values():
            batch.flush()
    candidates = {kind: [part for kinds in batches for part in kinds[kind].parts] for kind in _CANDIDATES}
    merged = {kind: _merge_sections(xp, candidates[kind], len(sections), nx * ny) for kind in _CANDIDATES}
    supersampling = _supersampling(rasters)
    return [InterfaceGeometry(**{kind: merged[kind][section] for kind in _CANDIDATES}, supersampling=supersampling)
            for section in range(len(sections))]


def _window_cells(count, window) -> np.ndarray:
    """The nearest window cell of every cell of an axis: padding repeats its material."""
    return np.clip(np.arange(count), window.start, window.stop - 1)


def _sample_boxes(axes) -> tuple:
    """(first, last) sample coordinate of every cell over the _FineAxis of all rasters."""
    ends = [axis.coordinates.reshape(-1, axis.samples)[:, [0, -1]] for axis in axes]
    return np.min([end[:, 0] for end in ends], axis=0), np.max([end[:, 1] for end in ends], axis=0)


def _strips(cells, shape, samples) -> list:
    """[(i_start, i_stop)] strips of the grid whose crossed cells, the halo left out, hold at most STRIP_SAMPLES (or are
    one column of cells)."""
    held = np.concatenate(([0], np.cumsum(np.bincount(cells // shape[1], minlength=shape[0]))))
    most, strips, start = STRIP_SAMPLES // (samples[0] * samples[1]), [], 0
    while start < shape[0]:
        stop = max(int(np.searchsorted(held, held[start] + most, side='right')) - 1, start + 1)
        strips.append((start, stop))
        start = stop
    return strips


def _supersampling(rasters) -> tuple:
    """(fine, coarse) samples per cell of the rasters used (InterfaceGeometry metadata)."""
    return max(max(raster) for raster in rasters), min(min(raster) for raster in rasters)


class _FineAxis:
    """Host float64 fine samples of one axis: s sub-centres per cell (positions, for moments and centres) and the
    raster coordinates (PML / ghost cells repeat the nearest window centre, as the clamped build centres), sample
    widths, unwrapped positions of any fine index."""

    def __init__(self, edges, window, s, periodic):
        widths = np.diff(edges)
        centres = 0.5 * (edges[:-1] + edges[1:])
        positions = edges[:-1, None] + widths[:, None] * ((np.arange(s) + 0.5) / s)[None, :]
        self.positions = positions.ravel()
        coordinates = positions.copy()
        coordinates[:window.start] = centres[window.start]
        coordinates[window.stop:] = centres[window.stop - 1]
        self.coordinates = coordinates.ravel()
        self.sample_widths = np.repeat(widths / s, s)
        self.samples, self.size = s, self.coordinates.size
        self.period = float(edges[-1] - edges[0])
        self.periodic = periodic

    def index(self, fine_index):
        """Stored index of fine indices outside [0, size): wrapped (periodic) or clipped."""
        return np.mod(fine_index, self.size) if self.periodic else np.clip(fine_index, 0, self.size - 1)

    def unwrapped(self, fine_index):
        """Unclamped sample positions, continuous across a periodic edge (+ period per wrap): the moment offsets, so
        an interface the clamped PML cells extend keeps its exact normal there."""
        if not self.periodic:
            return self.positions[self.index(fine_index)]
        return self.positions[self.index(fine_index)] + self.period * np.floor_divide(fine_index, self.size)


class _WindowAxis:
    """A _FineAxis on the run backend from _HALO_CELLS cells before the grid to as many behind it (fine index f at
    f + offset): sample widths, unwrapped positions."""

    def __init__(self, xp, axis):
        self.samples, self.offset = axis.samples, _HALO_CELLS * axis.samples
        fine_index = np.arange(-self.offset, axis.size + self.offset)
        self.widths = xp.asarray(axis.sample_widths[axis.index(fine_index)], dtype=xp.float32)
        self.positions = xp.asarray(axis.unwrapped(fine_index))


class _RasterContext:
    """Grid data shared by the strips of one raster (array module, sampling, axes, shares); polar: the
    core.metric.Coordinates of a polar grid (x = r - radius_min, y the angle), None on a Cartesian one."""

    def __init__(self, xp, samples, cells, periodic, fine_x, fine_y, shares, fine_axis, polar=None):
        self.xp, self.samples, self.cells, self.periodic = xp, samples, cells, periodic
        self.fine_x, self.fine_y = fine_x, fine_y
        self.window_x, self.window_y = _WindowAxis(xp, fine_x), _WindowAxis(xp, fine_y)
        self.shares, self.fine_axis, self.polar = shares, fine_axis, polar
        self.radius_min = None if polar is None else polar.radius_min

    def windows(self, kind, cell_i, cell_j) -> tuple:
        """Indices (n, 3 sx), (n, 3 sy) into window_x / window_y of the 3-cell normal windows of locations."""
        (sx, sy), xp = self.samples, self.xp
        x_start = cell_i * sx + (sx // 2 if kind == 'faces_x' else 0) - sx + self.window_x.offset
        y_start = cell_j * sy + (sy // 2 if kind == 'faces_y' else 0) - sy + self.window_y.offset
        return x_start[:, None] + xp.arange(3 * sx)[None, :], y_start[:, None] + xp.arange(3 * sy)[None, :]


def _drawn(xp, x, y, polar) -> tuple:
    """Drawing-plane positions of samples (polar: core.metric.Coordinates, None on a Cartesian grid)."""
    return (x, y) if polar is None else to_cartesian(polar, False, x, y, xp)


def _paint(xp, expanded_selections, shapes, x_coordinates, y_coordinates, z=None, polar=None):
    """int16 (len(x), len(y)) paint_material_index on fine coordinates (3D: the cross-section at height z); both axes
    split into non-decreasing runs (periodic wraps and padding cells repeat coordinates) because rasterize_window needs
    non-decreasing centres. polar: the core.metric.Coordinates of a polar grid, whose samples are tested at their drawn
    positions."""
    if polar is not None:
        mapped = _drawn(xp, xp.asarray(x_coordinates)[:, None], xp.asarray(y_coordinates)[None, :], polar)
        object_mask = domain_object_rasterizer(shapes, None, None, xp, mapped=mapped)
        return paint_material_index(expanded_selections, object_mask, (x_coordinates.size, y_coordinates.size), xp)
    x_runs, y_runs = (np.split(values, np.flatnonzero(np.diff(values) < 0.0) + 1)
                      for values in (x_coordinates, y_coordinates))
    rows = []
    for x_run in x_runs:
        images = []
        for y_run in y_runs:
            object_mask = domain_object_rasterizer(shapes, x_run, y_run, xp, z=z)
            images.append(paint_material_index(expanded_selections, object_mask, (x_run.size, y_run.size), xp))
        rows.append(images[0] if len(images) == 1 else xp.concatenate(images, axis=1))
    return rows[0] if len(rows) == 1 else xp.concatenate(rows, axis=0)


class _Strip:
    """Fine samples of cells [i_start, i_stop) of one section with _HALO_CELLS on each side: int16 tiles (rows, sx, sy),
    one per material and one per crossed cell; tile_of = the row of every cell there, from `materials` = the
    paint_material_index of one sample per cell. Gathers the normal windows of the
    mixed locations it owns into the batches."""

    def __init__(self, context, painter, cells, materials, i_start, i_stop, coarse_index, section):
        xp, (sx, sy), (nx, ny) = context.xp, context.samples, context.cells
        self.context, self.i_start, self.i_stop = context, i_start, i_stop
        self.coarse_index, self.section = coarse_index, section
        columns = np.zeros(nx, dtype=bool)
        columns[_wrap_cells(np, np.arange(i_start - _HALO_CELLS, i_stop + _HALO_CELLS), nx, context.periodic[0])] = True
        cells = cells[columns[cells // ny]]
        plain = len(painter.expanded) + 1   # tiles of one material each, 0 = none
        self.tiles = xp.empty((plain + cells.size, sx, sy), dtype=xp.int16)
        self.tiles[:plain] = xp.arange(plain, dtype=xp.int16)[:, None, None]
        self.tile_of = materials.astype(xp.int32)
        self.tile_of.reshape(-1)[xp.asarray(cells)] = xp.arange(plain, plain + cells.size, dtype=xp.int32)
        x_samples = context.fine_x.coordinates.reshape(nx, sx)
        y_samples = context.fine_y.coordinates.reshape(ny, sy)
        step = max(1, PAINT_SAMPLES // (sx * sy))
        for start in range(0, cells.size, step):
            chunk = cells[start:start + step]
            x, y = x_samples[chunk // ny], y_samples[chunk % ny]
            one = _drawn(np, x[:, 0], y[:, 0], context.polar)
            x, y = _drawn(xp, xp.asarray(x)[:, :, None], xp.asarray(y)[:, None, :], context.polar)
            shape = (chunk.size, sx, sy)
            self.tiles[plain + start:plain + start + chunk.size] = painter.paint(
                chunk, xp.broadcast_to(x, shape), xp.broadcast_to(y, shape), one)

    def gather(self, batch):
        """Add to the batch the windows of its kind's locations owned by the strip whose averaging volume holds two
        materials (the batch computes them when full)."""
        context, xp, kind = self.context, self.context.xp, batch.kind
        nx = context.cells[0]
        rows, every = xp.arange(self.i_start, self.i_stop), slice(None)
        if kind == 'cells':
            low, high = self._extremes(every, every, rows)
        else:   # the upper half of the lower cell, the lower half of the upper one
            axis = 0 if kind == 'faces_x' else 1
            half = context.samples[axis] // 2
            if axis == 0:
                low, high = self._extremes(slice(half, None), every, rows)
                low_next, high_next = self._extremes(slice(None, half), every,
                                                     _wrap_cells(xp, rows + 1, nx, context.periodic[0]))
            else:
                low, high = self._extremes(every, slice(half, None), rows)
                low_next, high_next = (xp.roll(part, -1, axis=1)
                                       for part in self._extremes(every, slice(None, half), rows))
            low, high = xp.minimum(low, low_next), xp.maximum(high, high_next)
        mixed = low != high
        if kind != 'cells' and not context.periodic[axis]:   # the last hi face of a non-periodic axis is never updated
            if axis == 1:
                mixed[:, -1] = False
            elif self.i_stop == nx:
                mixed[-1, :] = False
        cell_i, cell_j = xp.nonzero(mixed)
        cell_i = cell_i + self.i_start
        start, total = 0, int(cell_i.size)
        while start < total:
            stop = min(start + batch.room(), total)
            batch.add(self._windows(kind, cell_i[start:stop], cell_j[start:stop]))
            start = stop

    def _extremes(self, x_part, y_part, rows) -> tuple:
        """(smallest, largest) material index among those samples of every cell of the columns `rows`."""
        part = self.tiles[:, x_part, y_part]
        tile_of = self.tile_of[rows]
        return part.min(axis=(1, 2))[tile_of], part.max(axis=(1, 2))[tile_of]

    def _windows(self, kind, cell_i, cell_j):
        """Batch arrays of locations: cells, the image values of the 3 x 3 cell normal window and the 4 x 4 coarse
        materials of cells -1 .. 2 from the lower cell."""
        context, xp = self.context, self.context.xp
        nx, ny = context.cells
        near = xp.arange(-1, 3, dtype=xp.int64)[None, :]
        near_i = _wrap_cells(xp, cell_i[:, None] + near, nx, context.periodic[0])
        near_j = _wrap_cells(xp, cell_j[:, None] + near, ny, context.periodic[1])
        return {'cell_i': cell_i, 'cell_j': cell_j, 'section': xp.full(cell_i.size, self.section, dtype=xp.int64),
                'values': self._window_values(kind, cell_i, near_i, near_j, cell_j),
                'near_material': self.coarse_index[near_i[:, :, None], near_j[:, None, :]]}


    def _window_values(self, kind, cell_i, near_i, near_j, cell_j):
        """int16 (n, 3 sx, 3 sy) samples of the normal windows, put together from the tiles of the cells near_i x near_j
        (-1 .. 2 from the location's); samples beyond a non-periodic side repeat the outermost ones."""
        context, xp = self.context, self.context.xp
        tiles = self.tile_of[near_i[:, :, None], near_j[:, None, :]]
        x_parts, y_parts = (_window_parts(count, kind == face)
                            for count, face in zip(context.samples, ('faces_x', 'faces_y')))
        values = xp.empty((cell_i.size,) + tuple(3 * count for count in context.samples), dtype=xp.int16)
        for i, x_from, x_to in x_parts:
            for j, y_from, y_to in y_parts:
                values[:, x_to, y_to] = self.tiles[tiles[:, i, j], x_from, y_from]
        for axis, (cell, face) in enumerate(((cell_i, 'faces_x'), (cell_j, 'faces_y'))):
            if context.periodic[axis]:
                continue
            count, last = context.samples[axis], context.cells[axis] - 1
            beyond = count // 2 if kind == face else count   # samples outside, before the first / behind the last cell
            sides = ((0, slice(None, beyond), beyond), (last - (kind == face), slice(-beyond, None), -beyond - 1))
            for edge_cell, outside, outermost in sides:
                rows = xp.flatnonzero(cell == edge_cell)
                if rows.size:
                    window = values[rows] if axis == 0 else values[rows].swapaxes(1, 2)
                    window[:, outside] = window[:, outermost][:, None]
                    values[rows] = window if axis == 0 else window.swapaxes(1, 2)
        return values


def _window_parts(count, shifted) -> list:
    """[(0 .. 3 for the cells -1 .. 2 from the location's, its samples, their place)] of a normal window of 3 x count
    samples along one axis: three cells, shifted half a cell up at a hi face along the axis."""
    if not shifted:
        return [(cell, slice(None), slice(cell * count, (cell + 1) * count)) for cell in range(3)]
    half = count // 2
    return [(0, slice(half, None), slice(0, half)), (1, slice(None), slice(half, half + count)),
            (2, slice(None), slice(half + count, half + 2 * count)),
            (3, slice(None, half), slice(half + 2 * count, None))]


class _Batch:
    """Gathered windows of at most `limit` mixed locations of one kind and raster (any strips and sections); flush
    appends their _chunk candidates to `parts`."""

    def __init__(self, context, kind, limit):
        self.context, self.kind, self.limit, self.parts = context, kind, limit, []
        self.pending, self.count = [], 0

    def room(self) -> int:
        return self.limit - self.count

    def add(self, gathered):
        self.pending.append(gathered)
        self.count += gathered['cell_i'].size
        if self.count >= self.limit:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        pending, xp = self.pending, self.context.xp
        self.pending, self.count = [], 0
        joined = pending[0] if len(pending) == 1 else {
            name: xp.concatenate([part[name] for part in pending]) for name in pending[0]}
        del pending
        self.parts.append(_chunk(self.context, self.kind, joined))


def _chunk(context, kind, batch):
    """Candidate arrays ('score' and 'section' included) of a batch's locations whose averaging volume holds two
    materials: fill fraction, normal, score, representatives and face-mean data."""
    xp = context.xp
    sx, sy = context.samples
    nx, ny = context.cells
    cell_i, block_j = batch['cell_i'], batch['cell_j']
    window_x, window_y = context.windows(kind, cell_i, block_j)
    window_x_unwrapped, window_y_unwrapped = context.window_x.positions[window_x], context.window_y.positions[window_y]
    radii = None if context.radius_min is None else window_x_unwrapped + context.radius_min
    window_x_widths, window_y_widths = context.window_x.widths[window_x], context.window_y.widths[window_y]
    x_weights = window_x_widths   # of the sample areas: dx, polar r dr (0 beyond the origin)
    if radii is not None:
        x_weights = x_weights * xp.maximum(radii, 0.0).astype(xp.float32)
    rows = xp.arange(cell_i.size)

    # area fractions of the two leading materials (sample areas weight the halves of a dual volume)
    values = batch['values'][:, sx:2 * sx, sy:2 * sy]
    areas = x_weights[:, sx:2 * sx][:, :, None] * window_y_widths[:, sy:2 * sy][:, None, :]
    present = xp.unique(values)
    counts = xp.stack([(areas * (values == material)).sum(axis=(1, 2)) for material in present.tolist()])
    del values, areas
    first = xp.argmax(counts, axis=0)
    count_a = counts[first, rows]
    counts[first, rows] = -1.0
    second = xp.argmax(counts, axis=0)
    count_b = xp.maximum(counts[second, rows], 0.0)
    material_a, material_b = present[first], present[second]
    fill = (count_a / xp.maximum(count_a + count_b, 1e-30)).astype(xp.float32)

    # location centre (between the two middle samples), local cell widths, normal of material a
    centre_x = 0.5 * (window_x_unwrapped[:, sx + sx // 2 - 1] + window_x_unwrapped[:, sx + sx // 2])
    centre_y = 0.5 * (window_y_unwrapped[:, sy + sy // 2 - 1] + window_y_unwrapped[:, sy + sy // 2])
    width_x = window_x_widths[:, sx] * sx
    width_y = window_y_widths[:, sy] * sy
    centre_radius = None
    if radii is not None:
        centre_radius = centre_x + context.radius_min
        width_y = width_y * centre_radius   # the arc
    normal_x, normal_y = _normal(xp, material_a, batch['values'], x_weights, window_y_widths,
                                 window_x_unwrapped, window_y_unwrapped, centre_x, centre_y, radii, centre_radius,
                                 xp.minimum(width_x, width_y) * _NORMAL_RADIUS_CELLS)
    score = xp.abs(normal_x if context.fine_axis == 0 else normal_y)
    if kind == 'cells':
        normal_square = xp.zeros(cell_i.size, dtype=xp.float32)
    else:
        normal_square = ((normal_x if kind == 'faces_y' else normal_y) ** 2).astype(xp.float32)

    # representative cells: the nearest candidate whose build material is a (b)
    candidate_i = xp.stack([_wrap_cells(xp, cell_i + di, nx, context.periodic[0])
                            for (di, _), _ in _CANDIDATES[kind]], axis=1)
    candidate_j = xp.stack([_wrap_cells(xp, block_j + dj, ny, context.periodic[1])
                            for (_, dj), _ in _CANDIDATES[kind]], axis=1)
    distance = xp.stack([(offset_x * width_x) ** 2 + (offset_y * width_y) ** 2
                         for _, (offset_x, offset_y) in _CANDIDATES[kind]], axis=1)
    candidate_material = batch['near_material'].reshape(cell_i.size, 16)[:, xp.asarray(_NEAR_SLOTS[kind])]
    cell_a, found_a = _nearest(xp, candidate_i, candidate_j, distance, candidate_material == material_a[:, None], ny)
    cell_b, found_b = _nearest(xp, candidate_i, candidate_j, distance, candidate_material == material_b[:, None], ny)
    # a sliver covering no candidate centre has no representative cell: that location stays unsmoothed
    keep = found_a & found_b & (count_b > 0.0)

    location = cell_i * ny + block_j
    if kind == 'cells':
        upper = location
        lower_share = xp.ones(cell_i.size, dtype=xp.float32)
        upper_share = xp.zeros(cell_i.size, dtype=xp.float32)
    else:
        if kind == 'faces_y':
            upper, along = cell_i * ny + _wrap_cells(xp, block_j + 1, ny, True), block_j
        else:
            upper, along = _wrap_cells(xp, cell_i + 1, nx, True) * ny + block_j, cell_i
        lower_share, upper_share = (share[along] for share in context.shares[kind])
    chunk = {'location': location, 'cell_a': cell_a, 'cell_b': cell_b, 'fill': fill,
             'normal_square': normal_square, 'upper_cell': upper, 'lower_share': lower_share,
             'upper_share': upper_share, 'score': score, 'section': batch['section']}
    return {name: array[keep] for name, array in chunk.items()}


def _normal(xp, material_a, values, x_weights, y_weights, x, y, centre_x, centre_y, radii, centre_radius, radius):
    """(n_x, n_y) float64 unit normal from the first moment of material a with the radial weight (1 - r^2 / R^2)+
    over the 3 x 3 cell windows of fine samples (material values, positions x and y) around the location centres (radial
    symmetry: exact direction for a straight interface); (sqrt(1/2), sqrt(1/2)) where the moment vanishes. x_weights: the
    samples' x widths, on a polar grid times r; there radii (samples) and centre_radius [m] turn the offsets into those
    of the drawing plane along the location's radial and angular directions (None: Cartesian)."""
    offset_y = y - centre_y[:, None]
    if radii is None:
        offset_x = (x - centre_x[:, None])[:, :, None]
        offset_y = offset_y[:, None, :]
    else:
        offset_x = radii[:, :, None] * xp.cos(offset_y)[:, None, :] - centre_radius[:, None, None]
        offset_y = radii[:, :, None] * xp.sin(offset_y)[:, None, :]
    radius_square = offset_x ** 2 + offset_y ** 2
    weights = xp.maximum(1.0 - radius_square / (radius ** 2)[:, None, None], 0.0)
    weights *= x_weights[:, :, None] * y_weights[:, None, :]
    scale = (weights * xp.sqrt(radius_square)).sum(axis=(1, 2))
    del radius_square
    weights *= values == material_a[:, None, None]
    moment_x = (weights * offset_x).sum(axis=(1, 2))
    moment_y = (weights * offset_y).sum(axis=(1, 2))
    length = xp.sqrt(moment_x ** 2 + moment_y ** 2)
    degenerate = length <= _DEGENERATE_MOMENT * scale
    safe_length = xp.where(degenerate, 1.0, length)
    diagonal = math.sqrt(0.5)
    return (xp.where(degenerate, diagonal, moment_x / safe_length),
            xp.where(degenerate, diagonal, moment_y / safe_length))


def _wrap_cells(xp, index, count, periodic):
    """Cell indices wrapped (periodic) or clipped into [0, count)."""
    return index % count if periodic else xp.clip(index, 0, count - 1)


def _nearest(xp, candidate_i, candidate_j, distance, match, ny):
    """(int64 flat index of the nearest matching candidate, bool found) per row."""
    masked = xp.where(match, distance, np.inf)
    choice = xp.argmin(masked, axis=1)
    rows = xp.arange(choice.size)
    found = xp.isfinite(masked[rows, choice])
    return candidate_i[rows, choice] * ny + candidate_j[rows, choice], found


def _merge(xp, parts, fields=None, set_class=None):
    """InterfaceSet (fields _SET_FIELDS; 3D: _SET_FIELDS_3D / InterfaceSet3D) of the candidates: per location the one
    of the highest score (2D: the raster whose fine axis is nearest the normal), sorted by location; empty arrays when
    there are none."""
    fields = _SET_FIELDS if fields is None else fields
    set_class = InterfaceSet if set_class is None else set_class
    if not parts:
        return set_class(**{name: xp.zeros(0, dtype=dtype) for name, dtype in fields.items()})
    joined = {name: xp.concatenate([part[name] for part in parts]) for name in parts[0]}
    order = xp.lexsort(xp.stack((-joined['score'].astype(xp.float64), joined['location'].astype(xp.float64))))
    location = joined['location'][order]
    first = xp.ones(location.size, dtype=xp.bool_)
    first[1:] = location[1:] != location[:-1]
    chosen = order[first]
    return set_class(**{name: xp.ascontiguousarray(joined[name][chosen].astype(dtype)) for name, dtype in fields.items()})


def _merge_sections(xp, parts, n_sections, plane_cells) -> list:
    """Per section the _merge InterfaceSet of candidate parts carrying a 'section' index (one merge on the key
    section x plane_cells + location, then split)."""
    if n_sections == 1:
        return [_merge(xp, parts)]
    merged = _merge(xp, [dict(part, location=part['section'] * plane_cells + part['location']) for part in parts])
    bounds = to_host(xp.searchsorted(merged.location, xp.arange(n_sections + 1, dtype=xp.int64) * plane_cells))
    return [InterfaceSet(**{name: (merged.location[start:stop] - section * plane_cells if name == 'location'
                                   else getattr(merged, name)[start:stop]) for name in _SET_FIELDS})
            for section, (start, stop) in enumerate(zip(bounds[:-1].tolist(), bounds[1:].tolist()))]


# ---- 3D (em_fdtd_3d): in-plane geometry per z run + horizontal interfaces sampled across run boundaries ----
# Approximation: within a run of z cells sharing one cross-section the interfaces are vertical (exact for z prisms; a
# taper / sphere is a stack of one-layer runs); between runs the cell-centre columns are sampled at Z_SAMPLES heights per
# half cell. Per location the candidate of the highest score wins (_SCORES).
Z_SAMPLES = 16
_KINDS_3D = ('faces_x', 'faces_y', 'faces_z')
_SCORES = {'z_normal': 3.0, 'in_plane': 2.0, 'in_plane_upper': 1.5, 'z_tangential': 1.0}
_SET_FIELDS_3D = {'location': 'int64', 'cell_a': 'int64', 'cell_b': 'int64', 'fill': 'float32',
                  'normal_square': 'float32'}


class _PlaneView:
    """The (x, y) plane of a Domain3D as the 2D Domain build_interface_geometry reads (grid widths, periodic flags,
    cell edges, physical window)."""

    def __init__(self, domain):
        grid, config = domain.grid, domain.boundary_config
        self.grid = SimpleNamespace(nx=grid.nx, ny=grid.ny, dx_arr=grid.dx_arr, dy_arr=grid.dy_arr)
        self.boundary_config = SimpleNamespace(periodic_x=_periodic(config, 'x'), periodic_y=_periodic(config, 'y'))
        self._edges = domain.cell_edges()[:2]
        self._window = domain.physical_window()[:2]

    def cell_edges(self):
        return self._edges

    def physical_window(self):
        return self._window


def _periodic(config, axis) -> bool:
    return config is not None and bool(config.periodic(axis))


def build_interface_geometry_3d(domain, shapes, expanded_selections, rasters=RASTERS, z_samples=Z_SAMPLES,
                                cells=False):
    """InterfaceGeometry3D of a Domain3D (approximation in the section header, arrays on domain.xp): per run of z cells
    with one cross-section (cross_section_runs at the clamped build centres) the 2D geometry lifted to its layers (E_x /
    E_y faces with the other in-plane normal component, E_z faces the cells' area mean); per run boundary the E_z faces
    whose two cells differ (not in-plane mixed) get the sampled z fill with n_z = 1, and E_x / E_y faces of the two
    boundary layers whose two columns hold the same material pair a tangential z fill. cells=True adds the interface
    cells (_interface_cells_3d; the faces stay the same); without it they cost nothing."""
    xp = domain.xp
    nx, ny, nz = domain.grid.shape
    x_centres, y_centres, z_centres = domain.host_centres()
    names = sorted({name for entities in expanded_selections if entities is not None for name in entities
                    if name in shapes and GEOMETRY_KINDS[shapes[name].kind].entity_kind == 'domain'})
    candidates = {kind: [] for kind in _KINDS_3D}
    if cells and domain.coordinates.polar:
        raise ValueError('interface cells need a Cartesian 3D domain: on a cylindrical sector the y widths are angles')
    interface_cells = _merged_cells(xp, []) if cells else None
    if names:
        # painted: the last few images by (box, cross-section key) (plain stacks repeat 2); box_reuse: rasterizer reuse
        # of the current box only
        reuse, painted, box_reuse = {}, {}, {'box': None, 'reuse': {}}

        def coarse_at(z, box=None):
            """int16 coarse paint index of the cross-section at height z: (nx, ny), or of box = (i0, i1, j0, j1)
            only (the box's centres rasterised; a cached full image is sliced)."""
            key = tuple(cross_section_key(name, shapes, float(z)) for name in names)
            if (box, key) in painted:
                return painted[(box, key)]
            if box is not None and (None, key) in painted:
                return painted[(None, key)][box[0]:box[1], box[2]:box[3]]
            if box is None:
                centres, shape, object_reuse = (x_centres, y_centres), (nx, ny), reuse
            else:
                if box_reuse['box'] != box:
                    box_reuse['box'], box_reuse['reuse'] = box, {}
                centres = (x_centres[box[0]:box[1]], y_centres[box[2]:box[3]])
                shape, object_reuse = (box[1] - box[0], box[3] - box[2]), box_reuse['reuse']
            object_mask = domain_object_rasterizer(shapes, *centres, xp, z=float(z), reuse=object_reuse)
            if len(painted) >= _PAINTED_KEPT:
                painted.pop(next(iter(painted)))
            painted[(box, key)] = paint_material_index(expanded_selections, object_mask, shape, xp)
            return painted[(box, key)]

        periodic_z = _periodic(domain.boundary_config, 'z')
        plane = _PlaneView(domain)
        runs = cross_section_runs(names, shapes, z_centres)
        sections = [(float(z_centres[k_start]), coarse_at(float(z_centres[k_start]))) for k_start, _ in runs]
        geometries = build_section_geometries(plane, shapes, expanded_selections, sections, rasters)
        # per run: (coarse int16 (nx, ny) at the run's centres, 2D InterfaceGeometry)
        run_data = [(coarse, geometry) for (_, coarse), geometry in zip(sections, geometries)]
        del sections, geometries
        for (k_start, k_stop), (_, geometry) in zip(runs, run_data):
            layers = xp.arange(k_start, k_stop, dtype=xp.int64)
            z_layers = layers if periodic_z or k_stop < nz else layers[:-1]   # the last z face is never updated
            for kind, part, layer_set, complement in (('faces_x', geometry.faces_x, layers, True),
                                                      ('faces_y', geometry.faces_y, layers, True),
                                                      ('faces_z', geometry.cells, z_layers, False)):
                candidates[kind].append(_lifted(xp, part, layer_set, layer_set, nz, complement, _SCORES['in_plane']))
        pairs = [(index - 1, index) for index in range(1, len(runs))]
        if periodic_z and len(runs) > 1:
            pairs.append((len(runs) - 1, 0))
        for lower, upper in pairs:
            _boundary_candidates(xp, domain, coarse_at, (runs[lower], runs[upper]), (run_data[lower], run_data[upper]),
                                 z_samples, candidates)
        if cells:
            run_of_layer = np.repeat(np.arange(len(runs)), [k_stop - k_start for k_start, k_stop in runs])
            interface_cells = _interface_cells_3d(domain, shapes, expanded_selections, names,
                                                  lambda k: run_data[run_of_layer[k]][0], _supersampling(rasters))
    return InterfaceGeometry3D(**{kind: _merge(xp, [part for part in candidates[kind] if part is not None],
                                               _SET_FIELDS_3D, InterfaceSet3D)
                                  for kind in _KINDS_3D},
                               supersampling=_supersampling(rasters), z_samples=int(z_samples), cells=interface_cells)


def _lifted(xp, part, location_layers, cell_layers, nz, complement, score):
    """Candidate dict of a 2D InterfaceSet on z layers (flat 2D f -> f nz + k): locations on location_layers, cells on
    cell_layers; complement = 1 - n^2 (the other in-plane component); None when empty."""
    if part.size == 0 or location_layers.size == 0:
        return None

    def lift(flat, layers):
        return (flat.astype(xp.int64)[None, :] * nz + layers[:, None]).ravel()
    count = int(location_layers.size)
    normal_square = 1.0 - part.normal_square if complement else part.normal_square
    return {'location': lift(part.location, location_layers), 'cell_a': lift(part.cell_a, cell_layers),
            'cell_b': lift(part.cell_b, cell_layers), 'fill': xp.tile(part.fill, count),
            'normal_square': xp.tile(normal_square.astype(xp.float32), count),
            'score': xp.full(count * part.size, score, dtype=xp.float32)}


def _boundary_candidates(xp, domain, coarse_at, runs, data, z_samples, candidates):
    """Append the run boundary's candidates (build_interface_geometry_3d) between the last layer kb of the lower run
    and the first layer ku of the upper run (ku = 0 on a periodic z wrap)."""
    nx, ny, nz = domain.grid.shape
    (_, lower_stop), (upper_start, _) = runs
    (coarse_a, geometry_a), (coarse_b, geometry_b) = data
    kb, ku = lower_stop - 1, upper_start
    z_edges, z_centres = domain.cell_edges()[2], domain.cell_centers()[2]
    window = domain.physical_window()[2]
    period = float(z_edges[-1] - z_edges[0])
    centre_lo, edge = float(z_centres[kb]), float(z_edges[kb + 1])
    centre_hi = float(z_centres[ku]) + (period if ku <= kb else 0.0)
    clamp = (float(z_centres[window.start]), float(z_centres[window.stop - 1]))
    periodic_z = _periodic(domain.boundary_config, 'z')
    # every face below reads the fractions only at columns whose two runs differ (pairs: both columns): sample their
    # bounding box, zeros elsewhere
    differ = coarse_a != coarse_b
    rows_cols = to_host(xp.concatenate((differ.any(axis=1), differ.any(axis=0))))
    rows, cols = np.flatnonzero(rows_cols[:nx]), np.flatnonzero(rows_cols[nx:])
    if rows.size == 0:   # no column changes material: only the upper run's in-plane cells on the boundary face
        candidates['faces_z'].append(_lifted(xp, geometry_b.cells, xp.full(1, kb, dtype=xp.int64),
                                             xp.full(1, ku, dtype=xp.int64), nz, False, _SCORES['in_plane_upper']))
        return
    box = (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)
    box_window = (slice(box[0], box[1]), slice(box[2], box[3]))
    box_a, box_b = coarse_a[box_window], coarse_b[box_window]

    def fractions(start, length):
        """Fractions (nx, ny) of the samples in [start, start + length] holding the lower / upper run's material (on
        the box)."""
        share_a = xp.zeros(box_a.shape, dtype=xp.float32)
        share_b = xp.zeros(box_a.shape, dtype=xp.float32)
        for sample in range(z_samples):
            height = start + length * (sample + 0.5) / z_samples
            if periodic_z:
                height = height - period if height > float(z_edges[-1]) else height
            else:
                height = min(max(height, clamp[0]), clamp[1])
            image = coarse_at(height, box)
            share_a += image == box_a
            share_b += image == box_b
        full_a = xp.zeros((nx, ny), dtype=xp.float32)
        full_b = xp.zeros((nx, ny), dtype=xp.float32)
        full_a[box_window] = share_a / z_samples
        full_b[box_window] = share_b / z_samples
        return full_a, full_b

    length_lo, length_hi = edge - centre_lo, centre_hi - edge
    lower_a, lower_b = fractions(centre_lo, length_lo)   # upper half of cell kb
    upper_a, upper_b = fractions(edge, length_hi)         # lower half of cell ku
    columns = xp.arange(nx * ny, dtype=xp.int64).reshape(nx, ny)

    # E_z faces (kb, kb + 1): z normal where the two cells differ and no run holds the column in-plane mixed
    in_plane = xp.zeros(nx * ny, dtype=xp.bool_)
    for geometry in (geometry_a, geometry_b):
        in_plane[geometry.cells.location] = True
    count_a = lower_a * length_lo + upper_a * length_hi
    count_b = lower_b * length_lo + upper_b * length_hi
    # an all-one-material sampling (interface between the last z sample and a cell centre) keeps fill 0 / 1: dropped,
    # the face would fall back to the arithmetic two-cell mean
    keep = (coarse_a != coarse_b) & ~in_plane.reshape(nx, ny) & (count_a + count_b > 0)
    flat = columns[keep]
    if flat.size:
        fill = count_a[keep] / (count_a[keep] + count_b[keep])
        candidates['faces_z'].append({'location': flat * nz + kb, 'cell_a': flat * nz + kb, 'cell_b': flat * nz + ku,
                                      'fill': fill.astype(xp.float32),
                                      'normal_square': xp.ones(flat.size, dtype=xp.float32),
                                      'score': xp.full(flat.size, _SCORES['z_normal'], dtype=xp.float32)})
    # columns in-plane mixed only in the upper run: its cell entries on the boundary E_z face
    candidates['faces_z'].append(_lifted(xp, geometry_b.cells, xp.full(1, kb, dtype=xp.int64),
                                         xp.full(1, ku, dtype=xp.int64), nz, False, _SCORES['in_plane_upper']))

    # E_x / E_y faces of layers kb and ku: both columns hold the same (lower, upper) material pair
    below = float(z_centres[kb] - z_edges[kb])        # lower half of cell kb: the lower run's material
    above = float(z_edges[ku + 1] - z_centres[ku])    # upper half of cell ku: the upper run's material
    for kind, axis in (('faces_x', 0), ('faces_y', 1)):
        periodic = _periodic(domain.boundary_config, 'xy'[axis])

        def partner(values):
            return xp.roll(values, -1, axis=axis)
        pair = (coarse_a == partner(coarse_a)) & (coarse_b == partner(coarse_b)) & (coarse_a != coarse_b)
        if not periodic:   # the last face of a non-periodic axis is never updated
            pair[(slice(None),) * axis + (-1,)] = False
        # (layer, other layer, z length of the layer's own material, of the other one) averaged over the two columns
        for layer, other, own_length, other_length in (
                (kb, ku, below + length_lo * 0.5 * (lower_a + partner(lower_a)),
                 length_lo * 0.5 * (lower_b + partner(lower_b))),
                (ku, kb, above + length_hi * 0.5 * (upper_b + partner(upper_b)),
                 length_hi * 0.5 * (upper_a + partner(upper_a)))):
            keep = pair & (other_length > 0)
            flat = columns[keep]
            if not flat.size:
                continue
            own, foreign = own_length[keep], other_length[keep]
            candidates[kind].append({'location': flat * nz + layer, 'cell_a': flat * nz + layer,
                                     'cell_b': flat * nz + other, 'fill': (own / (own + foreign)).astype(xp.float32),
                                     'normal_square': xp.zeros(flat.size, dtype=xp.float32),
                                     'score': xp.full(flat.size, _SCORES['z_tangential'], dtype=xp.float32)})


# ---- 3D interface cells (on request): fill of the cell's own volume and full unit normal ----
# Unlike the faces above (interfaces vertical within a layer) the cells are sampled in all three directions, in the
# cell's own units u_i = (r_i - centre_i) / w_i (w = its widths): an interface n . (r - centre) = c reads
# sum_i (n_i w_i) u_i = c, so its normal there is m ~ n_i w_i and n_i ~ m_i / w_i, on any aspect ratio and grading.
# - m: first moment of all that is not material a over the unit ball |u| < 1 with the weight 1 - |u|^2 (that of a with
#   the other sign). Isotropic weight: the moment of a half space points along m exactly. The cell's corners lie at
#   |u| = 0.87, so every plane through the cell cuts the ball. The sample lattice is symmetric about the centre:
#   axis-parallel interfaces come out exact, for any grading.
# - The moment vanishes for a layer centred on the cell (a film thinner than the cell) and is small for a plane that
#   only grazes a corner. There m is an eigenvector of the second moment of all that is not a: a set of planes across
#   one direction makes it axially symmetric about m. With a around the centre the rest lies out along m -> the largest
#   eigenvalue; with the rest around the centre (it is the layer) -> the smallest. A centred inclusion without any
#   direction (a small sphere) gets an arbitrary unit vector.
# - Lattices: a coarse one (4^3 per cell) finds the axis nearest m, then the 64 x 4 x 4 lattice fine along that axis
#   locates the interface to 1 / 128 of the cell along it, as the rasters of the faces.
# Beyond the window (PML and mirror ghost cells) the materials repeat the nearest window centre, as in _FineAxis.
CELL_CHUNK_SAMPLES = 1 << 22     # lattice samples evaluated at once (512 cells of the fine lattices)
_CELL_BYTES_PER_SAMPLE = 12      # their temporaries: int16 values, bool / float32 of the moments, float64 point tests
_FLAT_MOMENT = 0.01              # |moment| below this x the ball's |u| moment: second moment (a plane at |u| > 0.81)
# Nodes of the search for mixed cells, in cell widths from the centre: the middle five span the cell with both ends, so
# that no plane through it is missed. Scaled in by half a fine sample: an interface on a cell edge mixes no cell.
_NODES = np.linspace(-1.0, 1.0, 9)
_OWN_NODES = slice(2, 7)


def _merged_cells(xp, parts) -> InterfaceCells3D:
    """InterfaceCells3D of _CellSampler.layer parts (each cell in one part only), sorted by location."""
    if not parts:
        return InterfaceCells3D(*(xp.zeros(0, dtype=xp.int64) for _ in range(3)), xp.zeros(0, dtype=xp.float32),
                                xp.zeros((0, 3), dtype=xp.float32))
    joined = {name: xp.concatenate([part[name] for part in parts]) for name in parts[0]}
    order = xp.argsort(joined['location'])
    return InterfaceCells3D(**{name: xp.ascontiguousarray(array[order]) for name, array in joined.items()})


def _interface_cells_3d(domain, shapes, expanded_selections, names, layer_image, samples) -> InterfaceCells3D:
    """InterfaceCells3D of a Domain3D: names = the painted domain objects, layer_image(k) = the coarse int16 (nx, ny)
    material index of layer k, samples = (fine, coarse) per cell. Layers whose cross-section keeps over the reach of
    their normals share one evaluation per distinct cross-section."""
    sampler = _CellSampler(domain, shapes, expanded_selections, names, layer_image, samples)
    parts, uniform_layers = [], {}
    for k, heights in enumerate(sampler.nodes[2].tolist()):
        keys = {sampler.section_key(z, names) for z in heights}
        if len(keys) == 1:
            uniform_layers.setdefault(keys.pop(), []).append(k)
        else:
            parts += sampler.layer(k, [k], (0, -1, 1))
    for layers in uniform_layers.values():   # representative cells within the layer: they move with it
        parts += sampler.layer(layers[0], layers, (0,))
    return _merged_cells(domain.xp, parts)


class _SampleAxis:
    """Host cell centres and widths of one axis of a Domain3D and the material coordinate of any position."""

    def __init__(self, domain, axis):
        self.edges, self.centres = domain.cell_edges()[axis], domain.cell_centers()[axis]
        self.widths = np.diff(self.edges)
        self.window = domain.physical_window()[axis]
        self.periodic = _periodic(domain.boundary_config, 'xyz'[axis])

    def points(self, offsets):
        """float64 (cells, offsets) coordinates [m] of the points centre + offset x width of every cell: wrapped on a
        periodic axis, the nearest window centre outside the window."""
        points = self.centres[:, None] + self.widths[:, None] * offsets[None, :]
        low, high = self.edges[0], self.edges[-1]
        if self.periodic:
            points = low + np.mod(points - low, high - low)
        start, stop = self.window.start, self.window.stop
        points = np.where(points < self.edges[start], self.centres[start], points)
        return np.where(points > self.edges[stop], self.centres[stop - 1], points)


class _CellLattice:
    """(sx, sy, sz) even samples per cell over u in (-1, 1)^3 (twice as many per axis), ordered (z, x, y): the sample
    coordinates of every cell per axis (x, y on the run backend, z host), the samples of the cell itself, and the moment
    weights: first (samples, 3) and second (samples, 7: xx, yy, zz, xy, xz, yz, 1), scale = the |u| moment and
    mean_square = the mean |u|^2 of the whole ball."""

    def __init__(self, xp, axes, samples):
        offsets = [(np.arange(2 * count) + 0.5) / count - 1.0 for count in samples]
        self.x, self.y = (xp.asarray(axis.points(offset)) for axis, offset in zip(axes[:2], offsets[:2]))
        self.z = axes[2].points(offsets[2])
        self.shape = tuple(2 * samples[axis] for axis in (2, 0, 1))
        self.size = int(np.prod(self.shape))
        self.own = tuple(slice(samples[axis] // 2, 3 * samples[axis] // 2) for axis in (2, 0, 1))
        u_z, u_x, u_y = np.meshgrid(offsets[2], offsets[0], offsets[1], indexing='ij')
        square = u_x ** 2 + u_y ** 2 + u_z ** 2
        weight = np.maximum(1.0 - square, 0.0)
        self.scale = float((weight * np.sqrt(square)).sum())
        self.mean_square = float((weight * square).sum() / weight.sum())

        def weighted(factors):
            return xp.asarray(np.stack([(weight * factor).ravel() for factor in factors], axis=1).astype(np.float32))
        self.first = weighted((u_x, u_y, u_z))
        self.second = weighted((u_x ** 2, u_y ** 2, u_z ** 2, u_x * u_y, u_x * u_z, u_y * u_z, np.ones_like(square)))


class _CellSampler:
    """Interface cells of single layers of a Domain3D: finds the cells two materials share and samples each on its own
    lattice (the material of the points from the objects near the chunk, _mapped_section_mask at the sample heights)."""

    def __init__(self, domain, shapes, expanded_selections, names, layer_image, samples):
        self.xp = xp = domain.xp
        self.shapes, self.expanded, self.names, self.layer_image = shapes, expanded_selections, names, layer_image
        self.boxes = {name: bounding_box(name, shapes) for name in names}
        self.shape = domain.grid.shape
        axes = [_SampleAxis(domain, axis) for axis in range(3)]
        self.periodic = tuple(axis.periodic for axis in axes)
        self.width_x, self.width_y = (xp.asarray(axis.widths) for axis in axes[:2])
        self.widths_z = axes[2].widths
        fine, coarse = samples
        # per axis the host (cells, 9) node coordinates
        self.nodes = [axis.points(_NODES * (1.0 - 1.0 / fine)) for axis in axes]
        self.coarse_lattice = _CellLattice(xp, axes, (coarse,) * 3)
        self.fine_lattices = [_CellLattice(xp, axes, tuple(fine if axis == fine_axis else coarse for axis in range(3)))
                              for fine_axis in range(3)]

    def section_key(self, z, names):
        """Hashable key of the cross-sections of `names` at height z (equal keys: equal materials)."""
        return tuple(cross_section_key(name, self.shapes, z) for name in names)

    def layer(self, k, layers, layer_offsets) -> list:
        """Parts (arrays of InterfaceCells3D by name) of the interface cells of layer k, repeated on every one of
        `layers`; the representative cells lie in the layers k + layer_offsets."""
        xp = self.xp
        i, j = xp.nonzero(self._mixed(k))
        if not i.size:
            return []
        lattice = self.coarse_lattice
        fine_axis = []
        for chunk in _chunks(int(i.size), lattice):
            values = self._values(k, i[chunk], j[chunk], lattice)
            normal = _ball_normal(xp, values, _leading_materials(xp, values, lattice)[0], lattice)
            fine_axis.append(xp.argmax(xp.abs(normal), axis=1))
            del values
        fine_axis = xp.concatenate(fine_axis)
        parts = []
        for axis, lattice in enumerate(self.fine_lattices):
            rows = xp.flatnonzero(fine_axis == axis)
            for chunk in _chunks(int(rows.size), lattice):
                cells = self._cells(k, i[rows[chunk]], j[rows[chunk]], lattice, layer_offsets)
                parts += [dict(cells, **{name: cells[name] + (layer - k) for name in ('location', 'cell_a', 'cell_b')})
                          for layer in layers]
        return parts

    def _mixed(self, k):
        """bool (nx, ny): cells of layer k with two materials among their 5 x 5 x 5 nodes."""
        xp, (nx, ny, _) = self.xp, self.shape
        sections = {self.section_key(z, self.names): z for z in self.nodes[2][k, _OWN_NODES].tolist()}
        x_nodes, y_nodes = (nodes[:, _OWN_NODES] for nodes in self.nodes[:2])
        count = x_nodes.shape[1]
        mixed = xp.zeros((nx, ny), dtype=xp.bool_)
        strip = max(1, _COLUMN_SAMPLES // (count * count * ny))
        for start in range(0, nx, strip):
            stop = min(start + strip, nx)
            low = high = None
            for z in sections.values():
                image = _paint(xp, self.expanded, self.shapes, x_nodes[start:stop].ravel(), y_nodes.ravel(), z)
                image = image.reshape(stop - start, count, ny, count)
                section_low, section_high = image.min(axis=(1, 3)), image.max(axis=(1, 3))
                low = section_low if low is None else xp.minimum(low, section_low)
                high = section_high if high is None else xp.maximum(high, section_high)
            mixed[start:stop] = low != high
        return mixed

    def _values(self, k, i, j, lattice):
        """int16 (cells, 2 sz, 2 sx, 2 sy) paint_material_index of the lattice samples of the cells (i, j, k)."""
        xp = self.xp
        x, y = lattice.x[i], lattice.y[j]
        shape = (int(i.size), x.shape[1], y.shape[1])
        x_points, y_points = xp.broadcast_to(x[:, :, None], shape), xp.broadcast_to(y[:, None, :], shape)
        near = self._names_near(x, y)
        values = xp.empty((shape[0], *lattice.shape), dtype=xp.int16)
        previous = image = None
        for sample, z in enumerate(lattice.z[k].tolist()):
            key = self.section_key(z, near)
            if key != previous:
                def object_mask(name, z=z):
                    if name not in near:
                        return None
                    return (slice(None),), _mapped_section_mask(name, self.shapes, x_points, y_points, xp, z)
                image, previous = paint_material_index(self.expanded, object_mask, shape, xp), key
            values[:, sample] = image
        return values

    def _names_near(self, x, y) -> list:
        """The objects whose xy bounding box reaches the box of the sample coordinates (one host sync per chunk)."""
        x_lo, x_hi, y_lo, y_hi = to_host(self.xp.stack((x.min(), x.max(), y.min(), y.max()))).tolist()
        margin = 1e-6 * (abs(x_lo) + abs(x_hi) + abs(y_lo) + abs(y_hi))   # rounded tests accept points beyond the box
        return [name for name, (x0, y0, x1, y1) in self.boxes.items()
                if x0 - margin <= x_hi and x1 + margin >= x_lo and y0 - margin <= y_hi and y1 + margin >= y_lo]

    def _cells(self, k, i, j, lattice, layer_offsets) -> dict:
        """Arrays of InterfaceCells3D by name of the cells (i, j, k) that hold two materials with a representative cell
        each (as the faces: a sliver covering no centre nearby stays out)."""
        xp, (_, ny, nz) = self.xp, self.shape
        values = self._values(k, i, j, lattice)
        material_a, material_b, count_a, count_b = _leading_materials(xp, values, lattice)
        normal = _ball_normal(xp, values, material_a, lattice)
        del values
        widths = xp.stack((self.width_x[i], self.width_y[j], xp.full(i.size, self.widths_z[k], dtype=xp.float64)),
                          axis=1)
        normal = normal / widths                                  # own units -> metres
        normal /= xp.sqrt((normal ** 2).sum(axis=1))[:, None]
        cell_a, cell_b, found = self._representatives(k, i, j, widths, material_a, material_b, layer_offsets)
        keep = found & (count_b > 0)
        cells = {'location': (i * ny + j) * nz + k, 'cell_a': cell_a, 'cell_b': cell_b,
                 'fill': (count_a / xp.maximum(count_a + count_b, 1)).astype(xp.float32),
                 'normal': normal.astype(xp.float32)}
        return {name: array[keep] for name, array in cells.items()}

    def _representatives(self, k, i, j, widths, material_a, material_b, layer_offsets):
        """(flat cell of a, of b, bool both found): per cell the nearest cell centre among the 3 x 3 neighbours in the
        layers k + layer_offsets whose build material is a (b)."""
        xp, (nx, ny, nz) = self.xp, self.shape
        offset_i, offset_j = (xp.asarray(offsets) for offsets in
                              np.array([(di, dj) for di in (0, -1, 1) for dj in (0, -1, 1)], dtype=np.int64).T)
        near_i = _wrap_cells(xp, i[:, None] + offset_i[None, :], nx, self.periodic[0])
        near_j = _wrap_cells(xp, j[:, None] + offset_j[None, :], ny, self.periodic[1])
        in_plane = (offset_i[None, :] * widths[:, 0:1]) ** 2 + (offset_j[None, :] * widths[:, 1:2]) ** 2
        layers = [int(_wrap_cells(np, k + offset, nz, self.periodic[2])) for offset in layer_offsets]
        materials = xp.concatenate([self.layer_image(layer)[near_i, near_j] for layer in layers], axis=1)
        distance = xp.concatenate([in_plane + (offset * self.widths_z[k]) ** 2 for offset in layer_offsets], axis=1)
        plane = xp.concatenate([near_i * ny + near_j] * len(layers), axis=1)
        layer = xp.broadcast_to(xp.asarray(np.repeat(np.array(layers, dtype=np.int64), 9))[None, :], plane.shape)
        cell_a, found_a = _nearest(xp, plane, layer, distance, materials == material_a[:, None], nz)
        cell_b, found_b = _nearest(xp, plane, layer, distance, materials == material_b[:, None], nz)
        return cell_a, cell_b, found_a & found_b


def _chunks(count, lattice) -> list:
    """Slices of `count` cells holding at most CELL_CHUNK_SAMPLES samples of the lattice each."""
    step = max(1, CELL_CHUNK_SAMPLES // lattice.size)
    return [slice(start, min(start + step, count)) for start in range(0, count, step)]


def _leading_materials(xp, values, lattice) -> tuple:
    """(material a, material b, samples of a, samples of b): the two leading materials of the cells' own samples (all
    of equal volume); b counts 0 where a fills the cell."""
    own = values[(slice(None),) + lattice.own].reshape(values.shape[0], -1)
    present = xp.unique(own)
    counts = xp.stack([(own == material).sum(axis=1) for material in present.tolist()])
    rows = xp.arange(own.shape[0])
    first = xp.argmax(counts, axis=0)
    count_a = counts[first, rows]
    counts[first, rows] = -1
    second = xp.argmax(counts, axis=0)
    return present[first], present[second], count_a, xp.maximum(counts[second, rows], 0)


def _ball_normal(xp, values, material_a, lattice):
    """float32 (cells, 3) unit normal of material a in the cells' own units (section header)."""
    outside = (values.reshape(values.shape[0], -1) != material_a[:, None]).astype(xp.float32)
    moment = outside @ lattice.first
    length = xp.sqrt((moment ** 2).sum(axis=1))
    flat = length <= _FLAT_MOMENT * lattice.scale
    normal = moment / xp.where(flat, 1.0, length).astype(xp.float32)[:, None]
    rows = xp.flatnonzero(flat)
    if rows.size:
        normal[rows] = xp.asarray(_layer_normal(to_host(outside[rows] @ lattice.second), lattice.mean_square))
    return normal


def _layer_normal(second, mean_square) -> np.ndarray:
    """Host float32 (m, 3) unit normals from the (m, 7) second moments (_CellLattice.second) of all that is not a: the
    eigenvector of the largest eigenvalue where that lies farther out than the ball's mean |u|^2 (a around the centre),
    else of the smallest."""
    second = second.astype(np.float64)
    tensor = second[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
    vectors = np.linalg.eigh(tensor)[1]                           # columns, ascending eigenvalues
    outer = second[:, :3].sum(axis=1) >= mean_square * second[:, 6]
    return np.where(outer[:, None], vectors[:, :, 2], vectors[:, :, 0]).astype(np.float32)


# ---- CPU memory estimate (GUI-thread safe) ----
def _local_width(edges, lo, hi) -> float:
    """Mean width of the mesh cells overlapping [lo, hi] along one axis (the finest cell when none does)."""
    edges = np.asarray(edges, dtype=np.float64)
    widths = np.diff(edges)
    overlapping = (edges[1:] > lo) & (edges[:-1] < hi)
    return float(widths[overlapping].mean()) if overlapping.any() else float(widths.min())


def _polar_plane(mesh) -> bool:
    """Whether the MeshEstimate is a 2D polar (r, phi) grid."""
    window_map = getattr(mesh, 'domain_map', None)
    return mesh.z_edges is None and window_map is not None and window_map.kind == 'polar' and not window_map.line


def estimated_location_count(spec, shapes, mesh) -> int:
    """Rough interface location count: 3 per cell along the bounding-box perimeter of every object a material paints
    (not 'all'), capped at 3 per cell; 3D: 3 per cell face over the bounding-box sides and top / bottom (z extent
    clipped to the mesh); cells of the mean local widths under the box (a graded mesh's finest cell overcounts)."""
    three_d = mesh.z_edges is not None
    polar = _polar_plane(mesh)
    interface_cells = 0.0
    selections = [material.selection for material in spec.materials]
    for name, (x0, y0, x1, y1) in domain_object_boxes(spec, shapes, selections, skip_all=True):
        if polar:   # the box in (r, phi)
            x0, x1, y0, y1 = mesh.domain_map.logical_bounds((x0, y0, x1, y1))
        width, depth = max(x1 - x0, 0.0), max(y1 - y0, 0.0)
        dx, dy = _local_width(mesh.x_edges, x0, x1), _local_width(mesh.y_edges, y0, y1)
        if not three_d:
            interface_cells += 2.0 * (depth / dy + width / dx)
            continue
        z_lo, z_hi = z_extent(name, shapes)
        z_lo, z_hi = max(z_lo, float(mesh.z_edges[0])), min(z_hi, float(mesh.z_edges[-1]))
        height = max(z_hi - z_lo, 0.0)
        dz = _local_width(mesh.z_edges, z_lo, z_hi)
        interface_cells += 2.0 * (depth * height / (dy * dz) + width * height / (dx * dz) + width * depth / (dx * dy))
    return int(min(3.0 * interface_cells, 3.0 * float(mesh.n_cells)))


def estimated_interface_cells(spec, shapes, mesh) -> int:
    """Rough count of InterfaceCells3D (one per three estimated locations: the cells along the sides of the bounding
    boxes, more than a curved surface cuts)."""
    return math.ceil(estimated_location_count(spec, shapes, mesh) / 3)


def _sampling_bytes(n_locations, n_cells, ny, polar=False) -> int:
    """Temporary bytes of the samples of one section of n_cells cells with n_locations interface locations of 3 kinds:
    the tiles of one strip of crossed cells, beside them the larger of one painting step and one gather batch."""
    samples_per_cell = SAMPLES_FINE * SAMPLES_COARSE
    crossed = min(max(math.ceil(n_locations / 3), 1), n_cells)
    held = min(STRIP_SAMPLES // samples_per_cell + 2 * _HALO_CELLS * ny, crossed)
    window_bytes = _POLAR_CHUNK_BYTES_PER_SAMPLE if polar else _CHUNK_BYTES_PER_SAMPLE
    return (2 * samples_per_cell * held + _STRIP_BYTES_PER_CELL * n_cells
            + max(_PAINT_BYTES_PER_SAMPLE * min(PAINT_SAMPLES, samples_per_cell * crossed),
                  window_bytes * min(LOCATION_CHUNK, crossed) * 9 * samples_per_cell))


def subpixel_memory_estimate(spec, registry, shapes, mesh) -> MemoryEstimate:
    """Interface geometry + the averaging buffers of every honouring physics (two of the three kinds each), build
    extra = the sampling (_sampling_bytes), the coarse paint image and both rasters' candidates; empty when off. 3D:
    with the interface cells where a physics asks for them (interface_cells_physics)."""
    honouring, _ = subpixel_smoothing_physics(spec, registry)
    if not honouring:
        return MemoryEstimate()
    n_locations = estimated_location_count(spec, shapes, mesh)
    if mesh.z_edges is not None:
        return _memory_estimate_3d(n_locations, mesh, honouring, interface_cells_physics(spec, registry))
    n_cells = int(mesh.n_cells)
    build_extra = (_sampling_bytes(n_locations, n_cells, int(mesh.ny), _polar_plane(mesh)) + 2 * n_cells
                   + 3 * BYTES_PER_LOCATION * n_locations)
    # per honouring physics its own item, the physics named last ("... '<name>' ..."): the solve flow books it at
    # that physics' set-up box, where the build allocates it (set_subpixel_smoothing in the physics' stages)
    buffers = _BUFFER_BYTES_PER_LOCATION * (2 * n_locations // 3)
    return MemoryEstimate.from_items((
        ('interface geometry (approximate)', BYTES_PER_LOCATION * n_locations),
        *((f"averaging buffers '{name}' (approximate)", buffers) for name in honouring),
    ), build_extra=build_extra).labelled('subpixel smoothing')


def subpixel_time_estimate(spec, registry, shapes, mesh) -> TimeEstimate:
    """Building the interface geometry on the cpu backend: 2D the cells the outlines cross (the real ones, found in
    milliseconds), 3D the estimated locations. Not priced on the gpu, where nothing was measured; empty when off."""
    honouring, _ = subpixel_smoothing_physics(spec, registry)
    if not honouring:
        return TimeEstimate()
    if solver_backend(spec) != 'cpu':
        return TimeEstimate(not_estimated=('samples along the outlines (never measured on a graphics card)',))
    if mesh.z_edges is not None:
        return TimeEstimate((TimeItem('samples along the outlines', 'location', float(
            estimated_location_count(spec, shapes, mesh)), 'guess', (HostStream(_HOST_BYTES_PER_LOCATION_3D),)),))
    return TimeEstimate((TimeItem('samples along the outlines', 'cell', float(_crossed_cell_count(spec, shapes, mesh)),
                                  'exact', (HostStream(_HOST_BYTES_PER_CROSSED_CELL),)),))


def _crossed_cell_count(spec, shapes, mesh) -> int:
    """Cells of a 2D MeshEstimate that build_section_geometries samples."""
    axes, window = [], []
    for edges, axis in ((mesh.x_edges, 'x'), (mesh.y_edges, 'y')):
        edges = np.asarray(edges, dtype=np.float64)
        cells = slice(int(mesh.npml_sides[f'{axis}_lo']), edges.size - 1 - int(mesh.npml_sides[f'{axis}_hi']))
        axes.append(_sample_boxes([_FineAxis(edges, cells, samples, False) for samples in RASTERS[0]]))
        window.append(cells)
    names = _outlined_names([expand_entities(spec, material.selection) for material in spec.materials], shapes)
    crossed = SampledCells(*axes, tuple(window), mesh.domain_map if _polar_plane(mesh) else None).crossed(names, shapes)
    return np.unique(np.concatenate([np.zeros(0, dtype=np.int64), *crossed.values()])).size


def _outlined_names(expanded_selections, shapes) -> list:
    """Objects with an outline of their own (edge_cells.outline_objects) under the selections that name objects."""
    selected = [name for entities in expanded_selections if entities is not None and 'all' not in entities
                for name in entities]
    return outline_objects([name for name in selected if name in shapes
                            and GEOMETRY_KINDS[shapes[name].kind].entity_kind == 'domain'], shapes)


_FACE_INDEX_BYTES_PER_CELL = 2        # em_fdtd_3d uint16 face override index (physics/em3d/subpixel_smoothing3d;
                                      # em_fdfd_3d, which has none, is counted alike: a small overestimate)
_FACE_BYTES_PER_LOCATION = 30         # its refresh buffers per location: uploaded kind positions (int64), values (3 x
                                      # float32), ids, uploaded cells (int64); host between refreshes
_HOST_FACE_BYTES_PER_LOCATION = BYTES_PER_LOCATION_3D + 16   # host copy per honouring physics: the geometry arrays,
                                      # (em_fdtd_3d) kind positions and override cells
_REFRESH_BYTES_PER_LOCATION = 48      # re-quantisation temporaries of a refresh (material_index3d on 1D arrays)


def _memory_estimate_3d(n_locations, mesh, honouring, averaged=()) -> MemoryEstimate:
    """3D: per honouring physics the full-grid face index kept on the device and a host copy of the geometry (both 3D
    types copy it to the host: the device geometry lives through the build only); build extra = the device geometry,
    one cross-section's 2D geometry build (_sampling_bytes), both runs' z-sample fractions, the lifted candidates, a
    refresh (its buffers and one face kind's geometry upload). averaged (physics names): also the InterfaceCells3D, on
    the device through the build (parts, joined arrays and result; one kind's share of the locations) beside a chunk of
    its sampling, and a host copy for each of them."""
    n_plane = int(mesh.nx) * int(mesh.ny)
    cell_bytes = BYTES_PER_INTERFACE_CELL_3D * math.ceil(n_locations / 3) if averaged else 0
    # the sections' samples and the cells' sampling do not overlap
    build_extra = (max(_sampling_bytes(n_locations, n_plane, int(mesh.ny)),
                       _CELL_BYTES_PER_SAMPLE * CELL_CHUNK_SAMPLES if averaged else 0)
                   + 3 * cell_bytes + 4 * n_plane + 6 * FLOAT32_BYTES * n_plane
                   + 2 * (BYTES_PER_LOCATION_3D + FLOAT32_BYTES) * n_locations
                   + BYTES_PER_LOCATION_3D * n_locations
                   + (_REFRESH_BYTES_PER_LOCATION + _FACE_BYTES_PER_LOCATION + BYTES_PER_LOCATION_3D // 3)
                   * n_locations)
    return MemoryEstimate.from_items(tuple(
        (f"face override index '{name}' (uint16 full grid)", _FACE_INDEX_BYTES_PER_CELL * int(mesh.n_cells))
        for name in honouring
    ), build_extra=build_extra, host_items=tuple(
        (f"interface geometry 3D host copy '{name}' (approximate)",
         _HOST_FACE_BYTES_PER_LOCATION * n_locations + (cell_bytes if name in averaged else 0))
        for name in honouring
    )).labelled('subpixel smoothing')
