"""Transfers between 3D Cartesian tensor grids and tetrahedron meshes, and between two tetrahedron meshes: the 3D twins
of fem.transfer (its FEMTransfer, kinds and conventions). 'interpolate' (fields): trilinear from the window cell centres
(clamped per axis: edge extension into padding / the PML shell) at the target dof points; FE evaluation at the tensor
cell centres (clamped into the window centre range) or the target dof points, clamped into the source mesh window and
located by fem.sampling3d.PointLocator3D (a point no element holds gets 0, as on triangles). 'conservative' (densities):
the window integral is kept; tensor padding and PML-shell elements get 0. Overlaps are sampled, not clipped (no exact
tetrahedron / box clipping in the package): each window element is cut into n^3 sub-tetrahedra
(quadrature3d.subdivided_tetrahedron_rule) at most one narrowest tensor cell across. Affine element geometry (Lagrange
evaluation stays affine on curved meshes: fem.sampling3d header). Host numpy (scipy inside functions); core.backend
only inside FEMTransfer.apply."""
import itertools
import math

import numpy as np

from .assembly import CsrAccumulator, _to_csr
from .elements3d import lagrange_basis_3d, tetrahedron_geometry
from .mesh3d import clamp_into_window_3d
from .quadrature3d import subdivided_tetrahedron_rule, tetrahedron_rule
from .transfer import SAMPLE_CHUNK, FEMTransfer, _axis_weights, _lagrange_check, _range_minimum, _require

# sub-tetrahedra per element side: ceil(SUBTETRAHEDRON_SPAN x longest element edge / narrowest window cell under the
# element's box), so a sub-tetrahedron (diameter <= 2 x longest edge / n: its one diagonal is the sum of two edges / n)
# is at most one cell across
SUBTETRAHEDRON_SPAN = 2.0
MAX_SUBDIVISIONS_3D = 32        # sub-tetrahedra per element side of a tensor transfer at most (ValueError beyond)
TETRAHEDRON_SUBDIVISIONS = 4    # sub-tetrahedra per target element side at most, tetrahedra -> tetrahedra


class _TensorWindow3D:
    """Full-grid edges per axis [m, window coordinates], the window slices and flat window / full-grid cell indices
    (C order, z fastest) of a 3D tensor grid."""

    def __init__(self, edges, window):
        if len(edges) != 3 or len(window) != 3:
            raise ValueError('3D tensor transfer: edges and window slices of three axes (x, y, z) expected')
        self.edges = tuple(np.asarray(axis_edges, dtype=np.float64) for axis_edges in edges)
        self.shape = tuple(len(axis_edges) - 1 for axis_edges in self.edges)
        self.offsets = tuple(int(axis_window.start or 0) for axis_window in window)
        stops = tuple(count if axis_window.stop is None else int(axis_window.stop)
                      for axis_window, count in zip(window, self.shape))
        self.window_edges = tuple(axis_edges[offset:stop + 1]
                                  for axis_edges, offset, stop in zip(self.edges, self.offsets, stops))
        self.window_centres = tuple(0.5 * (axis_edges[:-1] + axis_edges[1:]) for axis_edges in self.window_edges)
        self.n_window = tuple(len(centres) for centres in self.window_centres)
        if min(self.n_window) < 1:
            raise ValueError(f'3D tensor transfer: an empty window ({self.n_window} cells)')

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.shape))

    @property
    def n_window_cells(self) -> int:
        return int(np.prod(self.n_window))

    def full_index(self, ix, iy, iz):
        """Flat full-grid index of window cells (ix, iy, iz)."""
        (ox, oy, oz), (_, ny, nz) = self.offsets, self.shape
        return ((ix + ox) * ny + (iy + oy)) * nz + (iz + oz)

    def full_of_window(self, window_index):
        """Flat full-grid index of flat window cell indices."""
        return self.full_index(*np.unravel_index(window_index, self.n_window))

    def window_cell(self, points):
        """Int64 flat window cell holding each point (n, 3) (an edge point goes to the upper cell, clamped to the
        window)."""
        index = np.zeros(len(points), dtype=np.int64)
        for axis, axis_edges in enumerate(self.window_edges):
            cell = np.clip(np.searchsorted(axis_edges, points[:, axis], 'right') - 1, 0, self.n_window[axis] - 1)
            index = index * self.n_window[axis] + cell
        return index

    def cell_volumes(self):
        """Float64 flat window cell volumes [m^3]."""
        widths = [np.diff(axis_edges) for axis_edges in self.window_edges]
        return np.multiply.outer(np.multiply.outer(widths[0], widths[1]), widths[2]).ravel()

    def window_centre_points(self, window_index):
        """(k, 3) centres of flat window cells."""
        return np.column_stack([centres[index] for centres, index
                                in zip(self.window_centres, np.unravel_index(window_index, self.n_window))])

    def clamped_centres(self):
        """(n_cells, 3) full-grid cell centres with padding cells moved per axis to the nearest window centre."""
        axes = [np.clip(0.5 * (axis_edges[:-1] + axis_edges[1:]), centres[0], centres[-1])
                for axis_edges, centres in zip(self.edges, self.window_centres)]
        grid = np.meshgrid(*axes, indexing='ij')
        return np.column_stack([coordinate.ravel() for coordinate in grid])


# ---- tetrahedron helpers ----
def _locator_of(mesh, locator):
    if locator is None:
        from .sampling3d import PointLocator3D
        return PointLocator3D(mesh)
    if locator.mesh is not mesh:
        raise ValueError('3D transfer: the point locator belongs to another mesh than the dof map')
    return locator


def _window_elements(mesh) -> np.ndarray:
    """Int64 elements whose centroid lies in the window (not in the PML shell)."""
    return np.flatnonzero(mesh.window_elements())


def _edge_lengths(mesh) -> np.ndarray:
    ends = mesh.points[mesh.edges]
    return np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)


def _cell_subdivisions(mesh, elements, grid) -> np.ndarray:
    """Int64 (m,) sub-tetrahedra per side of each element of a tensor transfer (SUBTETRAHEDRON_SPAN: every
    sub-tetrahedron at most the narrowest window cell under the element's box across); ValueError above
    MAX_SUBDIVISIONS_3D."""
    corners = mesh.points[mesh.tets[elements]]                                          # (m, 4, 3)
    low, high = corners.min(axis=1), corners.max(axis=1)
    narrowest = np.full(len(elements), np.inf)
    for axis, axis_edges in enumerate(grid.window_edges):
        last = len(axis_edges) - 2
        first_cell = np.clip(np.searchsorted(axis_edges, low[:, axis], 'right') - 1, 0, last)
        last_cell = np.clip(np.searchsorted(axis_edges, high[:, axis], 'right') - 1, 0, last)
        narrowest = np.minimum(narrowest, _range_minimum(np.diff(axis_edges), first_cell, last_cell))
    longest = _edge_lengths(mesh)[mesh.element_edges[elements]].max(axis=1)
    counts = np.maximum(np.ceil(SUBTETRAHEDRON_SPAN * longest / narrowest), 1.0)
    if counts.size and counts.max() > MAX_SUBDIVISIONS_3D:
        raise ValueError(f'conservative transfer: a tetrahedron is {counts.max() / SUBTETRAHEDRON_SPAN:.0f} x wider '
                         f'than the tensor cells it covers (at most {MAX_SUBDIVISIONS_3D / SUBTETRAHEDRON_SPAN:.0f}): '
                         'refine the tetrahedron mesh there or coarsen the tensor grid')
    return counts.astype(np.int64)


def _samples(mesh, elements, degree, subdivisions):
    """Yield (elements, points (m, q, 3), weights w |det J| (m, q), reference points (q, 3)) per chunk of at most
    SAMPLE_CHUNK samples; subdivisions a number or one per element (one subdivided rule per distinct value)."""
    subdivisions = np.broadcast_to(np.asarray(subdivisions, dtype=np.int64), np.shape(elements))
    for count in np.unique(subdivisions):
        group = elements[subdivisions == count]
        rule = subdivided_tetrahedron_rule(degree, int(count))
        chunk = max(1, SAMPLE_CHUNK // len(rule.weights))
        for start in range(0, len(group), chunk):
            part = group[start:start + chunk]
            geometry = tetrahedron_geometry(mesh, part)
            yield part, geometry.points(rule.points), np.abs(geometry.determinant)[:, None] * rule.weights, rule.points


def _basis_rows(dofs, points, locator):
    """(point indices, dofs (k, n), basis values (k, n), elements (k,)) of points [m] inside the dof map's mesh
    (clamped into its window first)."""
    elements, reference = locator.locate(clamp_into_window_3d(points, dofs.mesh.window))
    inside = np.flatnonzero(elements >= 0)
    values, _ = lagrange_basis_3d(dofs.order, reference[inside], gradients=False)
    return inside, dofs.element_dofs[elements[inside]], values, elements[inside]


def _evaluation_matrix(dofs, points, n_rows, locator):
    """CSR (n_rows, dofs.n_dofs) evaluating a Lagrange field at points (row = point index)."""
    inside, element_dofs, values, _ = _basis_rows(dofs, points, locator)
    rows = np.broadcast_to(inside[:, None], element_dofs.shape).ravel()
    return _to_csr([rows], [element_dofs.ravel()], [values.ravel()], (n_rows, dofs.n_dofs))


def _element_volumes(dofs) -> np.ndarray:
    """Float64 (n_dofs,) element volumes at the dofs of a P0 map."""
    volumes = np.zeros(dofs.n_dofs)
    volumes[dofs.element_dofs[:, 0]] = dofs.mesh.volumes()
    return volumes


def _basis_integrals(dofs) -> np.ndarray:
    """Float64 (n_elements, n_local) exact int phi_n dV per element (affine: 6 V x the reference integrals)."""
    rule = tetrahedron_rule(max(dofs.order, 1))
    basis, _ = lagrange_basis_3d(dofs.order, rule.points, gradients=False)                # (q, n)
    return (6.0 * dofs.mesh.volumes())[:, None] * (rule.weights @ basis)[None, :]


def _check_lagrange(dofs, role):
    _lagrange_check(dofs, role)
    if not hasattr(dofs.mesh, 'tets'):
        raise ValueError(f'3D transfer {role}: a tetrahedron dof map (fem.dofs3d) expected')


# ---- public factories ----
def tensor_to_tetrahedra(kind, x_edges, y_edges, z_edges, window, target, target_locator=None) -> FEMTransfer:
    """Transfer from a 3D tensor grid (full-grid edges, window = (slice x, slice y, slice z) of its physical cells) to
    the target Lagrange dofs of a tetrahedron mesh: interpolate = trilinear from window centres at the dof points;
    conservative (P0 target) = sampled overlaps (one point per sub-tetrahedron), scaled per window cell so each
    cell's integral lands on the elements exactly (a cell no sample reached goes whole to the element holding its
    centre: target_locator, a PointLocator3D of the target mesh, built when None)."""
    _require(kind, target=target)
    _check_lagrange(target, 'target')
    grid = _TensorWindow3D((x_edges, y_edges, z_edges), window)
    if kind == 'interpolate':
        points = target.dof_points()
        weights = [_axis_weights(centres, points[:, axis]) for axis, centres in enumerate(grid.window_centres)]
        rows, cols, values = [], [], []
        for corner in itertools.product((0, 1), repeat=3):   # (lower, upper) per axis
            index = [weights[axis][side] for axis, side in enumerate(corner)]
            rows.append(np.arange(target.n_dofs))
            cols.append(grid.full_index(*index))
            values.append(weights[0][2 + corner[0]] * weights[1][2 + corner[1]] * weights[2][2 + corner[2]])
        matrix = _to_csr(rows, cols, values, (target.n_dofs, grid.n_cells))
        return FEMTransfer(kind, matrix, grid.shape, (target.n_dofs,))
    mesh = target.mesh
    elements = _window_elements(mesh)
    overlap = CsrAccumulator((target.n_dofs, grid.n_window_cells))
    for part, points, weights, _ in _samples(mesh, elements, 1, _cell_subdivisions(mesh, elements, grid)):
        overlap.add_entries(np.repeat(target.element_dofs[part, 0], weights.shape[1]),
                            grid.window_cell(points.reshape(-1, 3)), weights)
    overlap = _normalise_columns(overlap.result(), target, grid, target_locator)
    coo = overlap.tocoo()
    matrix = _to_csr([coo.row], [grid.full_of_window(coo.col)], [coo.data / _element_volumes(target)[coo.row]],
                     (target.n_dofs, grid.n_cells))
    return FEMTransfer(kind, matrix, grid.shape, (target.n_dofs,))


def _normalise_columns(overlap, target, grid, locator):
    """Scale each window cell column to the cell's exact volume; cells no sample reached go whole to the window element
    holding their centre (locator: of the target mesh, built only then when None)."""
    from scipy.sparse import diags

    volumes = grid.cell_volumes()
    sums = np.asarray(overlap.sum(axis=0)).ravel()
    scale = np.divide(volumes, sums, out=np.zeros_like(volumes), where=sums > 0.0)
    overlap = (overlap @ diags(scale)).tocsr()
    empty = np.flatnonzero(sums <= 0.0)
    if len(empty):
        element, _ = _locator_of(target.mesh, locator).locate(grid.window_centre_points(empty))
        hit = element >= 0
        hit[hit] = target.mesh.window_elements()[element[hit]]
        extra = _to_csr([target.element_dofs[element[hit], 0]], [empty[hit]], [volumes[empty[hit]]], overlap.shape)
        overlap = (overlap + extra).tocsr()
    return overlap


def tetrahedra_to_tensor(kind, source, x_edges, y_edges, z_edges, window, source_locator=None) -> FEMTransfer:
    """Transfer from source Lagrange dofs of a tetrahedron mesh to a 3D tensor grid: interpolate = FE evaluation at the
    cell centres (clamped into the window centre range; source_locator: a PointLocator3D of the source mesh, built when
    None); conservative = samples of the source density on its window elements (degree max(order, 1) per
    sub-tetrahedron: exact for the basis, so each element's integral is kept exactly and no renormalisation is needed)
    binned into window cells: the window integral exact, a window cell no sample reached gets 0."""
    _require(kind)
    _check_lagrange(source, 'source')
    grid = _TensorWindow3D((x_edges, y_edges, z_edges), window)
    if kind == 'interpolate':
        matrix = _evaluation_matrix(source, grid.clamped_centres(), grid.n_cells,
                                    _locator_of(source.mesh, source_locator))
        return FEMTransfer(kind, matrix, (source.n_dofs,), grid.shape)
    mesh = source.mesh
    elements = _window_elements(mesh)
    volumes = grid.cell_volumes()
    matrix = CsrAccumulator((grid.n_cells, source.n_dofs))
    degree = max(source.order, 1)
    for part, points, weights, reference in _samples(mesh, elements, degree, _cell_subdivisions(mesh, elements, grid)):
        cell = grid.window_cell(points.reshape(-1, 3)).reshape(weights.shape)
        basis, _ = lagrange_basis_3d(source.order, reference, gradients=False)              # (q, n)
        local = (weights / volumes[cell])[:, :, None] * basis[None, :, :]
        rows = np.broadcast_to(grid.full_of_window(cell)[:, :, None], local.shape)
        cols = np.broadcast_to(source.element_dofs[part][:, None, :], local.shape)
        matrix.add_entries(rows, cols, local)
    return FEMTransfer(kind, matrix.result(), (source.n_dofs,), grid.shape)


def tetrahedra_to_tetrahedra(kind, source, target, source_locator=None, target_locator=None) -> FEMTransfer:
    """Transfer between Lagrange dofs of two tetrahedron meshes: interpolate = source evaluated at the target dof
    points (clamped into the source window); conservative (P0 target) = target element means of the source density
    at sub-tetrahedron samples (n^3 per target element, n = longest target / shortest source edge, at most
    TETRAHEDRON_SUBDIVISIONS), each source window element's sampled basis integrals then corrected to its exact ones
    (_exact_total_entries): the window total is exact, and a source element no sample reached lands whole in the
    target element holding its centroid. Locators: PointLocator3D of either mesh, built when None."""
    _require(kind, target=target)
    _check_lagrange(source, 'source')
    _check_lagrange(target, 'target')
    source_locator = _locator_of(source.mesh, source_locator)
    if kind == 'interpolate':
        matrix = _evaluation_matrix(source, target.dof_points(), target.n_dofs, source_locator)
        return FEMTransfer(kind, matrix, (source.n_dofs,), (target.n_dofs,))
    elements = _window_elements(target.mesh)
    longest = float(_edge_lengths(target.mesh)[target.mesh.element_edges[elements]].max()) if elements.size else 0.0
    shortest = float(_edge_lengths(source.mesh).min())
    subdivisions = int(np.clip(math.ceil(longest / shortest), 1, TETRAHEDRON_SUBDIVISIONS))
    volumes = _element_volumes(target)
    matrix = CsrAccumulator((target.n_dofs, source.n_dofs))
    n_source = source.mesh.n_elements
    sampled = np.zeros((n_source, source.n_local))   # sampled int phi_n per source element
    shares = ([], [], [])                             # (source element, target row, sample weight)
    for part, points, weights, _ in _samples(target.mesh, elements, max(source.order, 1), subdivisions):
        sample_rows = np.repeat(target.element_dofs[part, 0], weights.shape[1])
        inside, element_dofs, values, owners = _basis_rows(source, points.reshape(-1, 3), source_locator)
        weight = weights.ravel()[inside]
        rows = sample_rows[inside]
        matrix.add_entries(np.broadcast_to(rows[:, None], element_dofs.shape), element_dofs,
                           (weight / volumes[rows])[:, None] * values)
        for local in range(source.n_local):
            sampled[:, local] += np.bincount(owners, weights=weight * values[:, local], minlength=n_source)
        for store, array in zip(shares, (owners, rows, weight)):
            store.append(array)
    shares = [np.concatenate(store) if store else np.zeros(0, dtype=dtype)
              for store, dtype in zip(shares, (np.int64, np.int64, np.float64))]
    _exact_total_entries(matrix, source, target, sampled, shares, volumes, target_locator)
    return FEMTransfer(kind, matrix.result(), (source.n_dofs,), (target.n_dofs,))


def _exact_total_entries(matrix, source, target, sampled, shares, volumes, target_locator) -> None:
    """Add to a conservative tetrahedra -> tetrahedra matrix, per source window element, the deficit exact - sampled of
    its basis integrals: spread over the target elements in proportion to the sample weight each got from it, or (no
    sample) whole to the target window element holding its centroid. Column totals are then the exact int phi_j (the
    3D fem.transfer._exact_total_entries)."""
    from scipy.sparse import diags
    exact = _basis_integrals(source)                                                    # (m, n)
    window = source.mesh.window_elements()
    deficit = np.where(window[:, None], exact - sampled, 0.0)
    owners, target_rows, weights = shares
    share = _to_csr([owners], [target_rows], [weights], (source.mesh.n_elements, target.n_dofs))
    totals = np.asarray(share.sum(axis=1)).ravel()
    covered = totals > 0.0
    coo = (diags(np.where(covered, 1.0 / np.where(covered, totals, 1.0), 0.0)) @ share).tocoo()   # sample fractions
    rows, cols, values = [], [], []
    for local in range(deficit.shape[1]):
        rows.append(coo.col)
        cols.append(source.element_dofs[coo.row, local])
        values.append(coo.data * deficit[coo.row, local] / volumes[coo.col])
    missed = np.flatnonzero(window & ~covered & (np.abs(exact).sum(axis=1) > 0.0))
    if missed.size:
        centroids = clamp_into_window_3d(source.mesh.centroids(missed), target.mesh.window)
        element, _ = _locator_of(target.mesh, target_locator).locate(centroids)
        hit = element >= 0
        hit[hit] = target.mesh.window_elements()[element[hit]]
        target_dofs = target.element_dofs[element[hit], 0]
        for local in range(deficit.shape[1]):
            rows.append(target_dofs)
            cols.append(source.element_dofs[missed[hit], local])
            values.append(exact[missed[hit], local] / volumes[target_dofs])
    matrix.add_entries(np.concatenate(rows), np.concatenate(cols), np.concatenate(values))
