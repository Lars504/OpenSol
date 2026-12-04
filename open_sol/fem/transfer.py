"""Transfers between tensor grids and triangle meshes, the GridTransfer interface
(apply(array, out=None)) over one host CSR. Kinds: 'interpolate' (fields: bilinear from window cell centres, FE
evaluation; clamped into the source window = edge extension into padding / the PML ring) and 'conservative'
(densities: the window integral is preserved exactly; tensor padding and ring elements get 0). Host numpy (scipy
inside functions); core.backend only inside FEMTransfer.apply (device copies of the matrix)."""
import math

import numpy as np

from .assembly import CsrAccumulator, _to_csr, _weights, element_areas, element_basis_integrals
from .elements import element_geometry, lagrange_values
from .mesher import clamp_into_window
from .quadrature import subdivided_rule
from .sampling import locator

TRANSFER_KINDS = ('interpolate', 'conservative')
TRIANGLE_SUBDIVISIONS = 16   # sub-triangles per element side at most, triangle -> triangle (totals corrected exactly)
SAMPLES_PER_CELL_SIDE = 2    # tensor transfers: sub-triangle edges <= cell width / this (every covered cell sampled)
MAX_SUBDIVISIONS = 512       # sub-triangles per element side of a tensor transfer at most (ValueError beyond)
SAMPLE_CHUNK = 1 << 20       # quadrature samples per vectorised block


class FEMTransfer:
    """Linear map source -> target: target.ravel() = matrix @ source.ravel() (host float64 CSR, shapes in the
    attributes); apply() runs on the array's backend with the matrix in the array's float / complex precision."""

    def __init__(self, kind, matrix, source_shape, target_shape):
        if kind not in TRANSFER_KINDS:
            raise ValueError(f'FEMTransfer: kind must be one of {TRANSFER_KINDS}, got {kind!r}')
        self.kind = kind
        self.matrix = matrix.tocsr()
        self.source_shape = tuple(source_shape)
        self.target_shape = tuple(target_shape)
        self._copies = {}   # (backend, dtype) -> matrix on that backend

    @property
    def nnz(self) -> int:
        return int(self.matrix.nnz)

    def apply(self, array, out=None):
        """Target-shaped array of the transferred source array (numpy or cupy); written into out when given."""
        from ..core.backend import array_module_of, sparse_module

        xp = array_module_of(array)
        if tuple(array.shape) != self.source_shape:
            raise ValueError(f'FEMTransfer.apply: source shape {tuple(array.shape)} != {self.source_shape}')
        dtype = np.result_type(array.dtype, np.float32)
        backend = 'cpu' if xp is np else 'gpu'
        matrix = self._copies.get((backend, dtype))
        if matrix is None:
            host = self.matrix.astype(dtype)
            matrix = host if backend == 'cpu' else sparse_module('gpu').csr_matrix(host)
            self._copies[(backend, dtype)] = matrix
        result = (matrix @ array.reshape(-1).astype(dtype, copy=False)).reshape(self.target_shape)
        if out is None:
            return result
        out[...] = result
        return out


# ---- tensor grid helpers ----
class _TensorWindow:
    """Full-grid edges (nx + 1, ny + 1) [m, window coordinates] and the window slices of a tensor grid."""

    def __init__(self, x_edges, y_edges, window):
        self.x_edges = np.asarray(x_edges, dtype=np.float64)
        self.y_edges = np.asarray(y_edges, dtype=np.float64)
        self.nx, self.ny = len(self.x_edges) - 1, len(self.y_edges) - 1
        window_x, window_y = window
        self.ox, self.oy = window_x.start or 0, window_y.start or 0
        stop_x = self.nx if window_x.stop is None else window_x.stop
        stop_y = self.ny if window_y.stop is None else window_y.stop
        self.wx_edges = self.x_edges[self.ox:stop_x + 1]
        self.wy_edges = self.y_edges[self.oy:stop_y + 1]
        self.wx_centres = 0.5 * (self.wx_edges[:-1] + self.wx_edges[1:])
        self.wy_centres = 0.5 * (self.wy_edges[:-1] + self.wy_edges[1:])
        self.n_window = (len(self.wx_centres), len(self.wy_centres))

    @property
    def shape(self):
        return self.nx, self.ny

    def full_index(self, window_x_index, window_y_index):
        return (window_x_index + self.ox) * self.ny + (window_y_index + self.oy)

    def cell_of(self, x, y):
        """Window cell (ix, iy) holding points (an edge point goes to the upper cell, clamped to the window)."""
        ix = np.clip(np.searchsorted(self.wx_edges, x, 'right') - 1, 0, self.n_window[0] - 1)
        iy = np.clip(np.searchsorted(self.wy_edges, y, 'right') - 1, 0, self.n_window[1] - 1)
        return ix, iy

    def cell_measures(self, axisymmetric):
        """Float64 (wx, wy) window cell areas, or int r dr dy for axisymmetric (r, z)."""
        widths_y = np.diff(self.wy_edges)
        if axisymmetric:
            return (0.5 * np.diff(self.wx_edges ** 2))[:, None] * widths_y[None, :]
        return np.diff(self.wx_edges)[:, None] * widths_y[None, :]

    def clamped_centres(self):
        """(nx * ny, 2) full-grid cell centres with padding cells moved to the nearest window centre."""
        centres_x = 0.5 * (self.x_edges[:-1] + self.x_edges[1:])
        centres_y = 0.5 * (self.y_edges[:-1] + self.y_edges[1:])
        centres_x = np.clip(centres_x, self.wx_centres[0], self.wx_centres[-1])
        centres_y = np.clip(centres_y, self.wy_centres[0], self.wy_centres[-1])
        grid_x, grid_y = np.meshgrid(centres_x, centres_y, indexing='ij')
        return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def _axis_weights(centres, values):
    """(lower index, upper index, lower weight, upper weight) of linear interpolation between centres, clamped."""
    if len(centres) == 1:
        zeros = np.zeros(len(values), dtype=np.int64)
        return zeros, zeros, np.ones(len(values)), np.zeros(len(values))
    clamped = np.clip(values, centres[0], centres[-1])
    lower = np.clip(np.searchsorted(centres, clamped, 'right') - 1, 0, len(centres) - 2)
    fraction = (clamped - centres[lower]) / (centres[lower + 1] - centres[lower])
    return lower, lower + 1, 1.0 - fraction, fraction


# ---- triangle helpers ----
def _require(kind, target=None):
    if kind not in TRANSFER_KINDS:
        raise ValueError(f'transfer kind must be one of {TRANSFER_KINDS}, got {kind!r}')
    if kind == 'conservative' and target is not None and target.order != 0:
        raise ValueError('a conservative transfer onto triangles needs a P0 (per element) target')


def _window_positions(dofs):
    """Positions (into dofs.elements) of the dof map's elements inside the window (not in the PML ring)."""
    return np.flatnonzero(dofs.mesh.pml_faces[dofs.elements] == 0)


def _covers_window(dofs):
    return bool((dofs.element_position[dofs.mesh.pml_faces == 0] >= 0).all())


def _longest_edge(mesh, elements):
    corners = mesh.points[mesh.triangles[elements]]
    lengths = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2)
    return float(lengths.max()) if len(lengths) else 0.0


def _subdivisions(element_size, sample_size):
    if not sample_size > 0.0:
        return 1
    return int(np.clip(math.ceil(element_size / sample_size), 1, TRIANGLE_SUBDIVISIONS))


def _range_minimum(values, lower, upper) -> np.ndarray:
    """min(values[lower[i] : upper[i] + 1]) per query (int arrays, lower <= upper; sparse table)."""
    levels = [np.asarray(values, dtype=np.float64)]
    while 2 ** len(levels) <= len(levels[0]):
        span = 2 ** (len(levels) - 1)
        levels.append(np.minimum(levels[-1][:-span], levels[-1][span:]))
    level = np.frexp((upper - lower + 1).astype(np.float64))[1] - 1   # floor(log2(length)), exact
    result = np.empty(len(lower))
    for k in np.unique(level):
        rows = level == k
        result[rows] = np.minimum(levels[k][lower[rows]], levels[k][upper[rows] - 2 ** int(k) + 1])
    return result


def _cell_subdivisions(mesh, elements, grid) -> np.ndarray:
    """Int64 (m,) sub-triangles per side of each element of a tensor transfer: sub-triangle edges <= the narrowest
    window cell under the element's bounding box / SAMPLES_PER_CELL_SIDE, so every window cell it covers holds a whole
    sub-triangle (no empty cells, no spikes from a global cap); ValueError above MAX_SUBDIVISIONS."""
    corners = mesh.points[mesh.triangles[elements]]                                    # (m, 3, 2)
    low, high = corners.min(axis=1), corners.max(axis=1)
    narrowest = np.full(len(elements), np.inf)
    for axis, edges in enumerate((grid.wx_edges, grid.wy_edges)):
        last = len(edges) - 2
        first_cell = np.clip(np.searchsorted(edges, low[:, axis], 'right') - 1, 0, last)
        last_cell = np.clip(np.searchsorted(edges, high[:, axis], 'right') - 1, 0, last)
        narrowest = np.minimum(narrowest, _range_minimum(np.diff(edges), first_cell, last_cell))
    longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    counts = np.maximum(np.ceil(SAMPLES_PER_CELL_SIDE * longest / narrowest), 1.0)
    if counts.size and counts.max() > MAX_SUBDIVISIONS:
        raise ValueError(f'conservative transfer: an element is {counts.max() / SAMPLES_PER_CELL_SIDE:.0f} x wider than '
                         f'the tensor cells it covers (at most {MAX_SUBDIVISIONS // SAMPLES_PER_CELL_SIDE}): refine the '
                         'triangle mesh there or coarsen the tensor grid')
    return counts.astype(np.int64)


def _samples(dofs, positions, degree, subdivisions, axisymmetric):
    """Yield (positions, points (m, q, 2), weights w det J [x r] (m, q), reference points (q, 2)) per chunk;
    subdivisions a number or one per position (one subdivided rule per distinct value)."""
    subdivisions = np.broadcast_to(np.asarray(subdivisions, dtype=np.int64), np.shape(positions))
    for count in np.unique(subdivisions):
        group = positions[subdivisions == count]
        rule = subdivided_rule(degree, int(count))
        chunk = max(1, SAMPLE_CHUNK // len(rule.weights))
        for start in range(0, len(group), chunk):
            part = group[start:start + chunk]
            geometry = element_geometry(dofs.mesh, dofs.elements[part], rule.points, dofs.geometry_order)
            yield part, geometry.points, _weights(geometry, rule, axisymmetric), rule.points


def _basis_rows(dofs, points):
    """(point indices, dofs (k, n), basis values (k, n), element positions (k,)) of points [m] inside the dof map's
    elements (clamped into the mesh window first)."""
    location = locator(dofs.mesh, dofs.geometry_order).locate(clamp_into_window(points, dofs.mesh.window))
    position = np.where(location.found, dofs.element_position[np.maximum(location.element, 0)], -1)
    inside = np.flatnonzero(position >= 0)
    values = lagrange_values(dofs.order, location.reference[inside])
    return inside, dofs.element_dofs[position[inside]], values, position[inside]


def _evaluation_matrix(dofs, points, n_rows, row_of_point=None):
    """CSR (n_rows, dofs.n_dofs) evaluating a Lagrange field at points (row = point index, or row_of_point[point])."""
    inside, element_dofs, values, _ = _basis_rows(dofs, points)
    rows = inside if row_of_point is None else row_of_point[inside]
    rows = np.broadcast_to(rows[:, None], element_dofs.shape).ravel()
    return _to_csr([rows], [element_dofs.ravel()], [values.ravel()], (n_rows, dofs.n_dofs))


def _lagrange_check(dofs, role):
    if dofs.family != 'lagrange':
        raise ValueError(f'transfer {role}: Lagrange (P0 / P1 / P2) dof maps only, got {dofs.family}')


# ---- public factories ----
def tensor_to_triangles(kind, x_edges, y_edges, window, target, axisymmetric=False) -> FEMTransfer:
    """Transfer from a tensor grid (full-grid edges, window = (slice x, slice y) of its physical cells) to the
    target Lagrange dofs: interpolate = bilinear from window centres at the dof points; conservative (P0 target) =
    sampled overlaps, scaled per cell so each window cell's integral lands on the elements exactly."""
    _require(kind, target=target)
    _lagrange_check(target, 'target')
    grid = _TensorWindow(x_edges, y_edges, window)
    if kind == 'interpolate':
        points = target.dof_points()
        lower_x, upper_x, weight_lx, weight_ux = _axis_weights(grid.wx_centres, points[:, 0])
        lower_y, upper_y, weight_ly, weight_uy = _axis_weights(grid.wy_centres, points[:, 1])
        rows = np.tile(np.arange(target.n_dofs), 4)
        cols = np.concatenate([grid.full_index(ix, iy) for ix, iy in ((lower_x, lower_y), (upper_x, lower_y),
                                                                      (lower_x, upper_y), (upper_x, upper_y))])
        values = np.concatenate([weight_lx * weight_ly, weight_ux * weight_ly, weight_lx * weight_uy,
                                 weight_ux * weight_uy])
        matrix = _to_csr([rows], [cols], [values], (target.n_dofs, grid.nx * grid.ny))
        return FEMTransfer(kind, matrix, grid.shape, (target.n_dofs,))
    positions = _window_positions(target)
    n_window = grid.n_window[0] * grid.n_window[1]
    subdivisions = _cell_subdivisions(target.mesh, target.elements[positions], grid)
    rows, cols, values = [], [], []
    for part, points, weights, _ in _samples(target, positions, 2, subdivisions, axisymmetric):
        ix, iy = grid.cell_of(points[..., 0].ravel(), points[..., 1].ravel())
        rows.append(np.repeat(target.element_dofs[part, 0], weights.shape[1]))
        cols.append(ix * grid.n_window[1] + iy)
        values.append(weights.ravel())
    overlap = _to_csr(rows, cols, values, (target.n_dofs, n_window))
    if _covers_window(target):
        overlap = _normalise_columns(overlap, target, grid, axisymmetric)
    areas = np.zeros(target.n_dofs)
    areas[target.element_dofs[:, 0]] = element_areas(target, axisymmetric)
    coo = overlap.tocoo()
    full_cols = grid.full_index(coo.col // grid.n_window[1], coo.col % grid.n_window[1])
    matrix = _to_csr([coo.row], [full_cols], [coo.data / areas[coo.row]], (target.n_dofs, grid.nx * grid.ny))
    return FEMTransfer(kind, matrix, grid.shape, (target.n_dofs,))


def _normalise_columns(overlap, target, grid, axisymmetric):
    """Scale each window cell column to the cell's exact measure; cells no sample reached go whole to the element
    holding their centre."""
    from scipy.sparse import diags

    measures = grid.cell_measures(axisymmetric).ravel()
    sums = np.asarray(overlap.sum(axis=0)).ravel()
    scale = np.divide(measures, sums, out=np.zeros_like(measures), where=sums > 0.0)
    overlap = (overlap @ diags(scale)).tocsr()
    empty = np.flatnonzero(sums <= 0.0)
    if len(empty):
        ix, iy = empty // grid.n_window[1], empty % grid.n_window[1]
        centres = np.column_stack([grid.wx_centres[ix], grid.wy_centres[iy]])
        element = locator(target.mesh, target.geometry_order).locate(centres).element
        position = np.where(element >= 0, target.element_position[np.maximum(element, 0)], -1)
        hit = position >= 0
        extra = _to_csr([target.element_dofs[position[hit], 0]], [empty[hit]], [measures[empty[hit]]], overlap.shape)
        overlap = (overlap + extra).tocsr()
    return overlap


def triangles_to_tensor(kind, source, x_edges, y_edges, window, axisymmetric=False) -> FEMTransfer:
    """Transfer from source Lagrange dofs to a tensor grid: interpolate = FE evaluation at the (clamped) cell centres;
    conservative = degree-4 samples of the source density on its window elements (sub-triangles per element from the
    cells under it: _cell_subdivisions) binned into window cells (the window integral exact)."""
    _require(kind)
    _lagrange_check(source, 'source')
    grid = _TensorWindow(x_edges, y_edges, window)
    n_cells = grid.nx * grid.ny
    if kind == 'interpolate':
        matrix = _evaluation_matrix(source, grid.clamped_centres(), n_cells)
        return FEMTransfer(kind, matrix, (source.n_dofs,), grid.shape)
    positions = _window_positions(source)
    measures = grid.cell_measures(axisymmetric)
    subdivisions = _cell_subdivisions(source.mesh, source.elements[positions], grid)
    matrix = CsrAccumulator((n_cells, source.n_dofs))   # COO parts converted in batches, not re-added per chunk
    degree = 6 if axisymmetric else 4   # P2 density x det J (x r): exact on curved elements
    for part, points, weights, reference in _samples(source, positions, degree, subdivisions, axisymmetric):
        ix, iy = grid.cell_of(points[..., 0].ravel(), points[..., 1].ravel())
        basis = lagrange_values(source.order, reference)                        # (q, n)
        local = weights[:, :, None] * basis[None, :, :] / measures[ix, iy].reshape(weights.shape)[:, :, None]
        rows = np.broadcast_to(grid.full_index(ix, iy).reshape(weights.shape)[:, :, None], local.shape)
        cols = np.broadcast_to(source.element_dofs[part][:, None, :], local.shape)
        matrix.add_entries(rows, cols, local)
    return FEMTransfer(kind, matrix.result(), (source.n_dofs,), grid.shape)


def triangles_to_triangles(kind, source, target, axisymmetric=False) -> FEMTransfer:
    """Transfer between Lagrange dofs of two triangle meshes: interpolate = source evaluated at the target dof points;
    conservative (P0 target) = target element means of the source density at sub-quadrature points, each source
    element's sampled basis integrals then corrected to its exact ones (_exact_total_entries): the window total is
    exact, and a source element no sample reached (a small absorber in a coarse target element) lands whole in the
    target element holding its centroid."""
    _require(kind, target=target)
    _lagrange_check(source, 'source')
    _lagrange_check(target, 'target')
    if kind == 'interpolate':
        matrix = _evaluation_matrix(source, target.dof_points(), target.n_dofs)
        return FEMTransfer(kind, matrix, (source.n_dofs,), (target.n_dofs,))
    positions = _window_positions(target)
    source_edges = source.mesh.points[source.mesh.edges]
    shortest_source = float(np.linalg.norm(source_edges[:, 1] - source_edges[:, 0], axis=1).min())
    subdivisions = _subdivisions(_longest_edge(target.mesh, target.elements[positions]), shortest_source)
    areas = np.zeros(target.n_dofs)
    areas[target.element_dofs[:, 0]] = element_areas(target, axisymmetric)
    matrix = CsrAccumulator((target.n_dofs, source.n_dofs))
    n_source = len(source.elements)
    sampled = np.zeros((n_source, source.element_dofs.shape[1]))   # sampled int phi_n per source element
    shares = ([], [], [])                                           # (source position, target row, sample weight)
    for part, points, weights, _ in _samples(target, positions, 2, subdivisions, axisymmetric):
        sample_rows = np.repeat(target.element_dofs[part, 0], weights.shape[1])
        inside, element_dofs, values, owners = _basis_rows(source, points.reshape(-1, 2))
        weight = weights.ravel()[inside]
        scale = (weight / areas[sample_rows[inside]])[:, None] * values
        rows = np.broadcast_to(sample_rows[inside][:, None], element_dofs.shape)
        matrix.add_entries(rows, element_dofs, scale)
        for local in range(sampled.shape[1]):
            sampled[:, local] += np.bincount(owners, weights=weight * values[:, local], minlength=n_source)
        for store, array in zip(shares, (owners, sample_rows[inside], weight)):
            store.append(array)
    shares = [np.concatenate(store) if store else np.zeros(0, dtype=dtype)
              for store, dtype in zip(shares, (np.int64, np.int64, np.float64))]
    _exact_total_entries(matrix, source, target, sampled, shares, areas, axisymmetric)
    return FEMTransfer(kind, matrix.result(), (source.n_dofs,), (target.n_dofs,))


def _exact_total_entries(matrix, source, target, sampled, shares, areas, axisymmetric) -> None:
    """Add to a conservative triangle -> triangle matrix, per source window element, the deficit exact - sampled of
    its basis integrals: spread over the target elements in proportion to the sample weight each got from it, or
    (no sample) whole to the target window element holding its centroid. Column totals are then the exact int phi_j."""
    from scipy.sparse import diags
    _, exact = element_basis_integrals(source, 4, axisymmetric)          # (m, n) int phi_n [x r]
    window = np.zeros(len(source.elements), dtype=bool)
    window[_window_positions(source)] = True
    deficit = np.where(window[:, None], exact - sampled, 0.0)
    owners, target_rows, weights = shares
    share = _to_csr([owners], [target_rows], [weights], (len(source.elements), target.n_dofs))
    totals = np.asarray(share.sum(axis=1)).ravel()
    covered = totals > 0.0
    coo = (diags(np.where(covered, 1.0 / np.where(covered, totals, 1.0), 0.0)) @ share).tocoo()   # sample fractions
    rows, cols, values = [], [], []
    for local in range(deficit.shape[1]):
        rows.append(coo.col)
        cols.append(source.element_dofs[coo.row, local])
        values.append(coo.data * deficit[coo.row, local] / areas[coo.col])
    missed = np.flatnonzero(window & ~covered & (np.abs(exact).sum(axis=1) > 0.0))
    if missed.size:
        centroids = source.mesh.points[source.mesh.triangles[source.elements[missed]]].mean(axis=1)
        target_locator = locator(target.mesh, target.geometry_order)
        element = target_locator.locate(clamp_into_window(centroids, target.mesh.window)).element
        position = np.where(element >= 0, target.element_position[np.maximum(element, 0)], -1)
        hit = (position >= 0) & (target.mesh.pml_faces[np.maximum(element, 0)] == 0)
        target_dofs = target.element_dofs[position[hit], 0]
        for local in range(deficit.shape[1]):
            rows.append(target_dofs)
            cols.append(source.element_dofs[missed[hit], local])
            values.append(exact[missed[hit], local] / areas[target_dofs])
    matrix.add_entries(np.concatenate(rows), np.concatenate(cols), np.concatenate(values))
