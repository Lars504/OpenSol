"""Transfer of cell-wise fields between two meshes of one model window that never mixes materials: each target cell
takes the mean of the source cells of its own material under it (box grids, triangle and tetrahedron meshes)."""
# Why not an interpolation: a gradient field (the E of an electrostatics) jumps at every material interface, its normal
# part by the ratio of the coefficients (~7 between lithium niobate and silica), and both solvers store the one-sided
# value of the cell's own material. A linear interpolation across the interface, or a plain overlap mean, would give the
# cells next to it a mixture of both sides.
# Rule, for target cell T of material m, source cells s with values u_s:
#     u_T = sum_s w_Ts u_s / sum_s w_Ts   over the s of material m,   w_Ts = |T and s|
# box -> box: exact overlaps; with an element mesh on either side: midpoint samples of T, at least
# _SAMPLES_PER_SOURCE_CELL per source cell width along each direction (at most _MAX_SAMPLES).
# A T without any source cell of its material under it (staircase edges of two box grids) takes the nearest one (cell
# centres), if that is a neighbour of the cell under T; else it is reported as missing (header of material_transfer).
# Errors, h / H the source / target cell size, u smooth inside the material:
# - a uniform u per material is exact; no value of another material enters, so there is no interface error;
# - T coarser: u_T is the mean over T, equal to the value at its centre to O(H^2);
# - T finer: u_T is the value of the source cell, off by up to h / 2 |grad u| at a point (first order), but with mean 0
#   over the source cell: an integral of u times a smooth weight (a mode's phase shift) is off by O(h^2);
# - a T served by its nearest cell: O(h) at a point, in a layer of cells of thickness ~h along the interface.
# Weights are plain volumes: in rings (r dr) the mean differs by O(H^2) too. PML cells take their neighbour in the
# window. Host numpy, scipy inside functions; apply() of the returned FEMTransfer runs on the array's backend.
from dataclasses import dataclass

import numpy as np

from ..core.constants import TENSOR_MESH
from .transfer import FEMTransfer

_SAMPLES_PER_SOURCE_CELL = 2       # samples of a target cell per source cell width
_MAX_SAMPLES = {2: 8, 3: 4}        # ... per side of the target cell at most (dimensions -> count)
_SLIVER = 1e-6                     # overlap of two box cells below this share of the target width: one edge, rounded
_ENTRY_CHUNK = 1 << 21             # overlap entries / sample coordinates handled at a time


@dataclass(frozen=True, eq=False)
class MaterialTransfer:
    """transfer: FEMTransfer, source array -> (k,) values of the target cells `cells` (flat numbers); missing: the
    requested target cells without a source cell of their material (left out of cells); n_nearest: cells of `cells`
    that take the nearest source cell of their material, none lying under them."""
    transfer: FEMTransfer
    cells: np.ndarray
    missing: np.ndarray
    n_nearest: int


def material_transfer(source, source_labels, target, target_labels, cells) -> MaterialTransfer:
    """MaterialTransfer onto the flat target cells `cells` of domain `target` from domain `source` (box grids of the
    same dimension or element meshes; one model window); labels: flat material number of every cell / element of each.
    missing: cells whose material has no source cell under them, nor one within a cell's reach (their distance <= the
    diagonals of the two source cells: that of the material and the one under them)."""
    if source.dimensions != target.dimensions:
        raise ValueError(f'material transfer: a {source.dimensions}D mesh and a {target.dimensions}D mesh')
    cells = np.asarray(cells, dtype=np.int64)
    source_labels, wanted = np.asarray(source_labels), np.asarray(target_labels)[cells]
    boxes = source.grid_kind == TENSOR_MESH and target.grid_kind == TENSOR_MESH
    parts = []
    for rows, columns, weights in (_overlaps if boxes else _samples)(source, target, cells):
        own = columns >= 0
        own &= source_labels[columns] == wanted[rows]
        parts.append((rows[own], columns[own], weights[own]))
    covered = np.zeros(len(cells), dtype=bool)
    for rows, _, _ in parts:
        covered[rows] = True
    bare = np.flatnonzero(~covered)
    nearest = _nearest_own_cells(source, source_labels, target, cells[bare], wanted[bare])
    found = nearest >= 0
    parts.append((bare[found], nearest[found], np.ones(int(found.sum()))))
    kept = np.ones(len(cells), dtype=bool)
    kept[bare[~found]] = False
    matrix = _row_means(parts, len(cells), len(source_labels))
    if not kept.all():
        matrix = matrix[kept]
    transfer = FEMTransfer('interpolate', matrix, source.materials.shape, (matrix.shape[0],))
    return MaterialTransfer(transfer, cells[kept], cells[~kept], int(found.sum()))


def _row_means(parts, n_rows, n_columns):
    """CSR of the weights of (rows, columns, weights) parts divided by their row sum (one entry: exactly 1)."""
    from scipy.sparse import csr_matrix

    rows, columns, weights = (np.concatenate(arrays) for arrays in zip(*parts))
    matrix = csr_matrix((weights, (rows, columns)), shape=(n_rows, n_columns))   # duplicates are summed
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    matrix.data /= np.repeat(sums, np.diff(matrix.indptr))
    return matrix


# ---- cells of a domain ----
def _window_indices(domain, cells) -> list:
    """Per-axis cell indices of flat box cells, a PML cell moved to its nearest window cell."""
    return [np.clip(index, window.start, window.stop - 1)
            for index, window in zip(np.unravel_index(cells, domain.materials.shape), domain.physical_window())]


def _centres(domain, cells) -> np.ndarray:
    """(k, d) centres of flat cells / elements, those of a PML layer moved to the window."""
    if domain.grid_kind != TENSOR_MESH:
        return domain.host_centroids()[cells]
    return np.column_stack([centres[index] for centres, index in zip(domain.cell_centers(),
                                                                     _window_indices(domain, cells))])


def _box_widths(domain, cells) -> np.ndarray:
    """(k, d) widths of flat box cells (PML cells: of their window neighbour)."""
    return np.column_stack([widths[index] for widths, index in zip(domain.cell_widths(),
                                                                  _window_indices(domain, cells))])


def _corners(domain, elements) -> np.ndarray:
    """(k, d + 1, d) corner points of elements."""
    mesh = domain.mesh
    return mesh.points[(mesh.triangles if domain.dimensions == 2 else mesh.tets)[elements]]


def _sizes(domain, cells) -> np.ndarray:
    """(k,) narrowest width of flat box cells; for elements the side of the square / cube of the same measure."""
    if domain.grid_kind == TENSOR_MESH:
        return _box_widths(domain, cells).min(axis=1)
    if domain.dimensions == 2:
        return np.sqrt(np.abs(domain.mesh.areas()[cells]))
    return np.cbrt(domain.mesh.volumes(cells))


def _reaches(domain, cells, scale) -> np.ndarray:
    """(k,) diagonal of flat box cells, longest edge of elements, in coordinates multiplied by scale (d,)."""
    if domain.grid_kind == TENSOR_MESH:
        return np.linalg.norm(_box_widths(domain, cells) * scale, axis=1)
    corners = _corners(domain, cells)
    longest = np.zeros(len(corners))
    for first in range(corners.shape[1]):
        for second in range(first):
            longest = np.maximum(longest, np.linalg.norm(corners[:, first] - corners[:, second], axis=1))
    return longest


def _holding_cells(domain, points) -> np.ndarray:
    """Int64 (k,) flat number of the window cell / element holding each point (moved into the window first), -1 where
    no element does."""
    if domain.grid_kind == TENSOR_MESH:
        indices = [np.clip(np.searchsorted(edges, points[:, axis], side='right') - 1, window.start, window.stop - 1)
                   for axis, (edges, window) in enumerate(zip(domain.cell_edges(), domain.physical_window()))]
        return np.ravel_multi_index(indices, domain.materials.shape)
    if domain.dimensions == 2:
        from .mesher import clamp_into_window
        return domain.point_locator().locate(clamp_into_window(points, domain.mesh.window)).element
    from .mesh3d import clamp_into_window_3d
    return domain.point_locator().locate(clamp_into_window_3d(points, domain.mesh.window))[0]


def _window_cells(domain) -> np.ndarray:
    """Flat bool: the cells / elements inside the window."""
    if domain.grid_kind != TENSOR_MESH:
        return domain.window_elements()
    window = np.zeros(domain.materials.shape, dtype=bool)
    window[domain.physical_window()] = True
    return window.ravel()


# ---- overlaps ----
def _axis_overlaps(source_edges, source_window, target_edges, target_window) -> tuple:
    """(count, first, piece, length) of one axis: target window cell t overlaps the source cells piece[first[t] :
    first[t] + count[t]] (full-grid indices) by length (slivers dropped; a cell beyond the source window: 1 on the last
    source cell, the edge extension)."""
    source = np.asarray(source_edges, dtype=np.float64)[source_window.start:source_window.stop + 1]
    target = np.asarray(target_edges, dtype=np.float64)[target_window.start:target_window.stop + 1]
    lower, upper = target[:-1], target[1:]
    slack, last = _SLIVER * (upper - lower), len(source) - 2
    lowest = np.clip(np.searchsorted(source, lower + slack, side='right') - 1, 0, last)
    highest = np.maximum(np.clip(np.searchsorted(source, upper - slack, side='left') - 1, 0, last), lowest)
    count = highest - lowest + 1
    first = np.cumsum(count) - count
    owner = np.repeat(np.arange(len(lower)), count)
    piece = lowest[owner] + np.arange(len(owner)) - first[owner]
    length = np.maximum(np.minimum(source[piece + 1], upper[owner]) - np.maximum(source[piece], lower[owner]), 0.0)
    length[np.bincount(owner, weights=length)[owner] <= 0.0] = 1.0
    return count, first, source_window.start + piece, length


def _overlaps(source, target, cells):
    """Yield (rows, flat source cells, overlap volumes) of two box grids for the flat target cells (row = position in
    cells)."""
    axes = [_axis_overlaps(*pair) for pair in zip(source.cell_edges(), source.physical_window(), target.cell_edges(),
                                                  target.physical_window())]
    indices = [index - window.start for index, window in zip(_window_indices(target, cells),
                                                             target.physical_window())]
    totals = np.ones(len(cells), dtype=np.int64)
    for (count, _, _, _), index in zip(axes, indices):
        totals *= count[index]
    ends = np.cumsum(totals)
    start = 0
    while start < len(cells):
        done = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, done + _ENTRY_CHUNK, side='right')))
        number = totals[start:stop]
        rows = np.repeat(np.arange(start, stop), number)
        local = np.arange(len(rows)) - np.repeat(np.cumsum(number) - number, number)   # 0 .. number - 1 per row
        weights, columns = np.ones(len(rows)), []
        for (count, first, piece, length), index in zip(reversed(axes), reversed(indices)):
            held = index[rows]
            entry = first[held] + local % count[held]
            local = local // count[held]
            columns.insert(0, piece[entry])
            weights *= length[entry]
        yield rows, np.ravel_multi_index(columns, source.materials.shape), weights
        start = stop


def _samples(source, target, cells):
    """Yield (rows, flat source cells holding the sample or -1, weights) of midpoint samples of the target cells, an
    element mesh on either side (row = position in cells)."""
    dimensions = target.dimensions
    boxes = target.grid_kind == TENSOR_MESH
    chunk = _ENTRY_CHUNK // dimensions
    for start in range(0, len(cells), chunk):
        part = cells[start:start + chunk]
        centres = _centres(target, part)
        holding = _holding_cells(source, centres)
        width = np.full(len(part), np.inf)
        located = holding >= 0
        width[located] = _sizes(source, holding[located])
        if boxes:
            low = np.column_stack([edges[index] for edges, index in zip(target.cell_edges(),
                                                                        _window_indices(target, part))])
            sides = _box_widths(target, part)
        else:
            corners = _corners(target, part)
            sides = _sizes(target, part)[:, None]
        counts = np.clip(np.ceil(_SAMPLES_PER_SOURCE_CELL * sides / width[:, None]), 1,
                         _MAX_SAMPLES[dimensions]).astype(np.int64)
        if not boxes:
            counts[~target.window_elements()[part]] = 1   # a PML element: the point its centroid was moved to
        groups, group = np.unique(counts, axis=0, return_inverse=True)
        group = np.ravel(group)
        for number, count in enumerate(groups):
            rows = np.flatnonzero(group == number)
            if count.max() == 1:
                yield start + rows, holding[rows], np.ones(len(rows))
                continue
            shares, weights = _box_rule(count) if boxes else _element_rule(dimensions, int(count[0]))
            step = max(1, chunk // len(weights))
            for first in range(0, len(rows), step):
                block = rows[first:first + step]
                points = (low[block, None, :] + shares * sides[block, None, :] if boxes
                          else np.einsum('qk,mkd->mqd', shares, corners[block]))
                yield (start + np.repeat(block, len(weights)),
                       _holding_cells(source, points.reshape(-1, dimensions)), np.tile(weights, len(block)))


def _box_rule(count) -> tuple:
    """((q, d) cell fractions of the centres of count[axis] equal parts per axis, (q,) equal weights)."""
    axes = np.meshgrid(*[(np.arange(number) + 0.5) / number for number in count], indexing='ij')
    fractions = np.column_stack([axis.ravel() for axis in axes])
    return fractions, np.ones(len(fractions))


def _element_rule(dimensions, count) -> tuple:
    """((q, d + 1) barycentric coordinates, (q,) weights) of samples of an element cut count times along each edge."""
    if dimensions == 2:
        from .quadrature import subdivided_rule as subdivided
    else:
        from .quadrature3d import subdivided_tetrahedron_rule as subdivided
    rule = subdivided(1, count)
    return np.column_stack([1.0 - rule.points.sum(axis=1), rule.points]), rule.weights


# ---- nearest cell of the own material ----
def _nearest_own_cells(source, source_labels, target, cells, wanted) -> np.ndarray:
    """Int64 (k,) flat window cell of the source nearest to each flat target cell among those of its material `wanted`,
    -1 where the material has none or its nearest lies beyond the reach of material_transfer."""
    nearest = np.full(len(cells), -1, dtype=np.int64)
    if not len(cells):
        return nearest
    from scipy.spatial import cKDTree

    scale = np.ones(source.dimensions)
    if source.coordinates.polar:   # the angle axis [rad] as an arc [m] at the mean radius
        scale[1] = source.coordinates.radius_min + 0.5 * source.size_x
    centres = _centres(target, cells)
    holding = _holding_cells(source, centres)
    window = _window_cells(source)
    for label in np.unique(wanted):
        rows = np.flatnonzero(wanted == label)
        candidates = np.flatnonzero(window & (source_labels == label))
        if not candidates.size:
            continue
        distance, position = cKDTree(_centres(source, candidates) * scale).query(centres[rows] * scale)
        found = candidates[position]
        under = np.where(holding[rows] >= 0, holding[rows], found)
        reached = distance <= _reaches(source, found, scale) + _reaches(source, under, scale)
        nearest[rows[reached]] = found[reached]
    return nearest
