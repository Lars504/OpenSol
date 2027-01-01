"""Planar layout of a density design region: the plane cells its densities live on (every design cell of a 2D tensor
region, the columns of a z-extruded one), their conic filter, images of them and the outline of the region above a
threshold as closed rings (marching squares with sub-cell interpolation). Host numpy; the length-scale constraint and
check (length_scale), the study and the fab export (model.fab_layout) all read a design through this one class."""
import numpy as np


class DesignLayout:
    """Cells (cell_i[k], cell_j[k]) (box-local, density order) of the rectilinear grid x_edges, y_edges [m] (float64,
    the bounding box of the region), with the filter entries (rows, cols, weights) of rho_tilde = W rho between them
    and the filter radius [m]."""

    def __init__(self, cell_i, cell_j, x_edges, y_edges, filter_radius, filter_entries):
        self.cell_i = np.asarray(cell_i, dtype=np.int64)
        self.cell_j = np.asarray(cell_j, dtype=np.int64)
        self.x_edges = np.asarray(x_edges, dtype=np.float64)
        self.y_edges = np.asarray(y_edges, dtype=np.float64)
        self.filter_radius = float(filter_radius)
        self.filter_entries = filter_entries
        self.strip_axis = None   # 0 | 1: strips following one another along it, one cell across (a 2D cross-section)
        self.n_cells = int(self.cell_i.size)
        self.shape = (self.x_edges.size - 1, self.y_edges.size - 1)

    @property
    def widths(self) -> tuple:
        """(x widths, y widths) [m] of the box columns / rows."""
        return np.diff(self.x_edges), np.diff(self.y_edges)

    @property
    def lateral_widths(self) -> tuple:
        """Per axis lengths are measured along ((x, y), or the one of a strip design): the width [m] of each layout
        cell."""
        widths = [axis_widths[index] for axis_widths, index in zip(self.widths, (self.cell_i, self.cell_j))]
        return tuple(widths) if self.strip_axis is None else (widths[self.strip_axis],)

    @property
    def centres(self) -> tuple:
        """(x centres, y centres) [m] of the box columns / rows."""
        return 0.5 * (self.x_edges[:-1] + self.x_edges[1:]), 0.5 * (self.y_edges[:-1] + self.y_edges[1:])

    @property
    def areas(self):
        """Plane area [m^2] of each layout cell (density order)."""
        x_widths, y_widths = self.widths
        return x_widths[self.cell_i] * y_widths[self.cell_j]

    @property
    def mask(self):
        """bool box image of the layout cells."""
        mask = np.zeros(self.shape, dtype=bool)
        mask[self.cell_i, self.cell_j] = True
        return mask

    def filtered(self, density):
        """rho_tilde = W rho per layout cell."""
        rows, cols, weights = self.filter_entries
        return np.bincount(rows, weights * density[cols], minlength=self.n_cells)

    def filter_transposed(self, gradient):
        """W^T g: dF/d rho of a dF/d rho_tilde per layout cell."""
        rows, cols, weights = self.filter_entries
        return np.bincount(cols, weights * gradient[rows], minlength=self.n_cells)

    def filled_image(self, values):
        """float64 box image of values (one per layout cell); a box cell outside the region takes its nearest layout
        cell's value (index distance), so interpolation near the region's rim never sees a foreign value."""
        image = np.zeros(self.shape)
        image[self.cell_i, self.cell_j] = values
        mask = self.mask
        if mask.all():
            return image
        from scipy.ndimage import distance_transform_edt
        nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        return image[tuple(nearest)]

    def result(self, values, threshold, extruded=False) -> dict:
        """The layout entry of the design_region result, which design_outline and the fab export read back: x_edges,
        y_edges [m], density (nx, ny) (filled_image of values), threshold (density >= threshold is solid) and whether
        the design is one shape along the extruded axis."""
        return {'x_edges': self.x_edges, 'y_edges': self.y_edges, 'density': self.filled_image(values),
                'threshold': float(threshold), 'extruded': bool(extruded)}


def design_outline(x_edges, y_edges, density, threshold, margin=0.0) -> list:
    """Closed rings ((n, 2) float64 [m], solid on the left: outer rings counter-clockwise, holes clockwise) of the solid
    density >= threshold: linear interpolation between the cell centres, constant from the outermost centres to the box
    edge and margin [m] beyond it, where the solid is cut off. The caller clips the margin to the drawn region and may
    find repeated points or rings touching at a point (an even-odd polygon boolean takes both)."""
    x_edges, y_edges = np.asarray(x_edges, dtype=np.float64), np.asarray(y_edges, dtype=np.float64)
    density = np.asarray(density, dtype=np.float64)
    if density.shape != (x_edges.size - 1, y_edges.size - 1):
        raise ValueError(f'design outline: density {density.shape} does not fit {x_edges.size - 1} x '
                         f'{y_edges.size - 1} cells')
    if not np.all(np.isfinite(density)):
        raise ValueError('design outline: the density has non-finite values')
    nodes = []
    for edges in (x_edges, y_edges):
        lo, hi = edges[0] - margin, edges[-1] + margin
        # the rim twice: the outer copy is void, so a cut-off solid closes exactly on the rim
        nodes.append(np.concatenate([[lo, lo], 0.5 * (edges[:-1] + edges[1:]), [hi, hi]]))
    values = np.pad(np.pad(density, 1, mode='edge'), 1, constant_values=float(threshold) - 1.0)
    return _level_rings(nodes[0], nodes[1], values, float(threshold))


def _level_rings(x, y, values, level) -> list:
    """Rings of values >= level on the node grid x, y (marching squares; the outermost nodes lie below the level). A
    square with two opposite solid corners joins them when its mean reaches the level."""
    inside = values >= level
    n_x, n_y = values.shape
    # crossings live on grid edges: horizontal (i, j)-(i + 1, j) first, then vertical (i, j)-(i, j + 1)
    n_horizontal = (n_x - 1) * n_y
    square_i, square_j = np.meshgrid(np.arange(n_x - 1), np.arange(n_y - 1), indexing='ij')
    corners = np.stack([inside[:-1, :-1], inside[1:, :-1], inside[1:, 1:], inside[:-1, 1:]])   # counter-clockwise
    mixed = corners.any(axis=0) & ~corners.all(axis=0)
    if not mixed.any():
        return []
    corners, square_i, square_j = corners[:, mixed], square_i[mixed], square_j[mixed]
    following = np.roll(corners, -1, axis=0)
    leaves, enters = corners & ~following, ~corners & following   # walking round the square, per side
    sides = np.stack([square_i * n_y + square_j,                                       # bottom
                      n_horizontal + (square_i + 1) * (n_y - 1) + square_j,            # right
                      square_i * n_y + square_j + 1,                                   # top
                      n_horizontal + square_i * (n_y - 1) + square_j])                 # left
    # solid on the left: a boundary piece starts where the walk leaves the solid and ends where it enters it
    column = np.arange(square_i.size)
    single = leaves.sum(axis=0) == 1
    first = np.argmax(leaves, axis=0)
    starts = [sides[first, column][single]]
    ends = [sides[np.argmax(enters, axis=0), column][single]]
    if not single.all():
        saddle = np.flatnonzero(~single)
        i, j = square_i[saddle], square_j[saddle]
        mean = 0.25 * (values[i, j] + values[i + 1, j] + values[i + 1, j + 1] + values[i, j + 1])
        turn = np.where(mean >= level, 1, -1)   # joined: the next entry; apart: the entry before
        for side in (first[saddle], first[saddle] + 2):
            starts.append(sides[side, saddle])
            ends.append(sides[(side + turn) % 4, saddle])
    starts, ends = np.concatenate(starts), np.concatenate(ends)
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    successor = np.searchsorted(starts, ends)
    if not (np.array_equal(starts[np.minimum(successor, starts.size - 1)], ends)
            and np.all(np.bincount(successor, minlength=starts.size) == 1)):
        raise RuntimeError('design outline: the boundary pieces do not close')
    points = _crossing_points(x, y, values, level, starts, n_horizontal)
    successor, visited, rings = successor.tolist(), bytearray(starts.size), []
    for start in range(len(successor)):
        if visited[start]:
            continue
        chain, current = [], start
        while not visited[current]:
            visited[current] = 1
            chain.append(current)
            current = successor[current]
        rings.append(points[chain])
    return rings


def _crossing_points(x, y, values, level, edges, n_horizontal):
    """(n, 2) points where the linear interpolation along the grid edges (ids of _level_rings) meets the level."""
    n_y = values.shape[1]
    horizontal = edges < n_horizontal
    index = np.where(horizontal, edges, edges - n_horizontal)
    stride = np.where(horizontal, n_y, n_y - 1)
    i, j = index // stride, index % stride
    i_next, j_next = i + horizontal, j + ~horizontal
    low, high = values[i, j], values[i_next, j_next]
    fraction = (level - low) / (high - low)
    return np.column_stack([x[i] + fraction * (x[i_next] - x[i]), y[j] + fraction * (y[j_next] - y[j])])
