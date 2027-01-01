"""Density design regions of the optimization study (C7): rho in [0, 1] per design cell -> area-weighted conic filter ->
tanh projection -> value = v_min + rho_bar^p (v_max - v_min) (a permittivity for the EM physics, p = 1; a conductivity
for the diffusion physics, SIMP p >= 1), and the transposed chain rule of a dJ/d value per cell. DesignMap is host numpy
only; DesignRegion keeps the cropped run-backend mask and writes the material arrays; ElementDesignRegion is its twin on
a per-element MaterialGrid (tetrahedra: the filter over element centroids, DesignMap.from_points, or one density per
column of a z-extruded design, DesignMap.extruded); TensorDesignRegion3D the one on the cells of a Domain3D. A planar
region also carries its core.design_layout.DesignLayout, which the length-scale constraint / check / clean-up
(core.length_scale) and the fab export read. Regions whose variables are the parameters of an outline (core.shape_map)
extend these classes."""
import math

import numpy as np

from .backend import to_host
from .constants import DTYPE
from .design_layout import DesignLayout

OBJECTIVE_FEATURE_TYPES = ('adjoint_objective', 'intensity_objective')   # features whose weighted sum is J
DESIGN_FEATURE_TYPES = ('design_region', 'shape_region')   # features whose variables an optimization study changes
# design variables that write no material array (em_fdfd_nonlinear: the domain sign of chi(2)); apart from the tuple
# above because they may lie on the cells of a design region
POLING_FEATURE = 'poling_design'
MIXTURE_GRADIENT = 'design_share'   # cell_gradients key: dJ/d share of the density 1 material on a mixture's cells
POLING_LENGTHS_TEXT = ('minimum_width / minimum_gap do not apply to a poling_design: its filter_radius sets the '
                       'narrowest domain. Set both to 0')   # validation and build


def _filter_entries(cell_i, cell_j, x_centres, y_centres, x_widths, y_widths, radius, cell_volumes):
    """COO (rows, cols, weights) of the filter over the design cells: W_ab = w_ab V_b / sum_b w_ab V_b with w_ab =
    max(0, radius - |c_a - c_b|) and V_b the design cell's volume (planar: area; rows sum to 1); radius <= 0 gives the
    identity."""
    n_cells = cell_i.size
    own = np.arange(n_cells)
    if not radius > 0.0:
        return own, own.copy(), np.ones(n_cells)
    i_start, j_start = int(cell_i.min()), int(cell_j.min())
    box_shape = (int(cell_i.max()) - i_start + 1, int(cell_j.max()) - j_start + 1)
    lookup = np.full(box_shape, -1, dtype=np.int64)   # box cell -> design index
    local_i, local_j = cell_i - i_start, cell_j - j_start
    lookup[local_i, local_j] = own
    # index offsets reaching `radius` with the finest box cells (an upper bound on graded meshes)
    reach_i = min(int(math.ceil(radius / float(x_widths[i_start:i_start + box_shape[0]].min()))), box_shape[0] - 1)
    reach_j = min(int(math.ceil(radius / float(y_widths[j_start:j_start + box_shape[1]].min()))), box_shape[1] - 1)
    rows, cols, weights = [], [], []
    for offset_i in range(-reach_i, reach_i + 1):
        neighbour_i = local_i + offset_i
        inside_i = (neighbour_i >= 0) & (neighbour_i < box_shape[0])
        for offset_j in range(-reach_j, reach_j + 1):
            neighbour_j = local_j + offset_j
            inside = inside_i & (neighbour_j >= 0) & (neighbour_j < box_shape[1])
            source = own[inside]
            neighbour = lookup[neighbour_i[inside], neighbour_j[inside]]
            present = neighbour >= 0
            source, neighbour = source[present], neighbour[present]
            distance = np.hypot(x_centres[cell_i[neighbour]] - x_centres[cell_i[source]],
                                y_centres[cell_j[neighbour]] - y_centres[cell_j[source]])
            weight = (radius - distance) * cell_volumes[neighbour]
            keep = weight > 0.0
            rows.append(source[keep])
            cols.append(neighbour[keep])
            weights.append(weight[keep])
    rows, cols, weights = np.concatenate(rows), np.concatenate(cols), np.concatenate(weights)
    weights /= np.bincount(rows, weights, minlength=n_cells)[rows]   # the own cell (distance 0) keeps every row > 0
    return rows, cols, weights


def point_filter_entries(centres, volumes, radius):
    """COO (rows, cols, weights) of the conic filter over unstructured design cells (centres (n, d) [m], volumes (n,)):
    W_ab = w_ab V_b / sum_b w_ab V_b with w_ab = max(0, radius - |c_a - c_b|), pairs within radius from one k-d tree
    (scipy.spatial.cKDTree.query_pairs: host memory ~ 24 B x the pairs); radius <= 0 gives the identity."""
    n_cells = len(volumes)
    own = np.arange(n_cells)
    if not radius > 0.0:
        return own, own.copy(), np.ones(n_cells)
    from scipy.spatial import cKDTree
    pairs = cKDTree(centres).query_pairs(radius, output_type='ndarray')   # (k, 2) i < j within radius (closed)
    first, second = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    distance = np.sqrt(np.sum((centres[first] - centres[second]) ** 2, axis=1))
    keep = distance < radius   # w_ab = 0 at distance == radius
    first, second, distance = first[keep], second[keep], distance[keep]
    rows = np.concatenate([own, first, second])
    cols = np.concatenate([own, second, first])
    weights = np.concatenate([radius * volumes, (radius - distance) * volumes[second],
                              (radius - distance) * volumes[first]])
    weights /= np.bincount(rows, weights, minlength=n_cells)[rows]   # the own cell keeps every row > 0
    return rows, cols, weights


def _column_entries(points, centres, areas, radius, own_column):
    """COO (rows, cols, weights) of the conic filter of planar columns (centres (c, 2) [m], areas) evaluated at the
    points (r, 2): rows sum to 1; a point no column reaches within radius takes its own column."""
    n_points = len(points)
    rows, cols, weights = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)
    if radius > 0.0:
        from scipy.spatial import cKDTree
        pairs = cKDTree(points).sparse_distance_matrix(cKDTree(centres), radius, output_type='ndarray')
        weights = (radius - pairs['v']) * areas[pairs['j']]
        keep = weights > 0.0
        rows, cols, weights = (pairs['i'][keep].astype(np.int64), pairs['j'][keep].astype(np.int64), weights[keep])
    missing = np.flatnonzero(np.bincount(rows, minlength=n_points) == 0)
    rows = np.concatenate([rows, missing])
    cols = np.concatenate([cols, own_column[missing]])
    weights = np.concatenate([weights, np.ones(missing.size)])
    weights /= np.bincount(rows, weights, minlength=n_points)[rows]
    return rows, cols, weights


def column_edges(positions, volumes) -> tuple:
    """(x edges, y edges) [m] of a uniform planar grid over the plane positions (n, 2) of unstructured design elements
    of these volumes [m^3], for DesignMap.extruded: pitch = the edge of a cube holding six median elements (the cell a
    structured mesh cuts into tetrahedra)."""
    positions = np.asarray(positions, dtype=np.float64)
    pitch = (6.0 * float(np.median(volumes))) ** (1.0 / 3.0)
    edges = []
    for values in positions.T:
        count = max(1, math.ceil(float(np.ptp(values)) / pitch + 1e-9))
        start = 0.5 * (float(values.min()) + float(values.max())) - 0.5 * count * pitch
        edges.append(start + pitch * np.arange(count + 1))
    return tuple(edges)


class DesignMap:
    """Host map of design densities rho (float64, one per design cell (cell_i[k], cell_j[k]) of the 1D centre / width
    arrays; n_variables of them, fewer than the n_cells values only for an extruded design) to the material value
    (eps_min / eps_max name the bounds whatever the property), and of a per-cell dJ/d value back to dJ/d rho; penalty p
    >= 1 interpolates rho_bar^p (SIMP; 1 = linear, the EM map); cell_volumes (one per design cell; None = planar areas)
    weight the filter and the fill fraction ((r, z): ring volumes)."""

    def __init__(self, cell_i, cell_j, x_centres, y_centres, x_widths, y_widths, eps_min, eps_max, filter_radius=0.0,
                 projection_beta=0.0, projection_eta=0.5, penalty=1.0, cell_volumes=None):
        self._set_settings(eps_min, eps_max, filter_radius, projection_beta, projection_eta, penalty)
        cell_i = np.asarray(cell_i, dtype=np.int64)
        cell_j = np.asarray(cell_j, dtype=np.int64)
        if cell_i.size == 0 or cell_i.shape != cell_j.shape:
            raise ValueError('design region needs at least one cell (equal-length cell index arrays)')
        self.n_cells = int(cell_i.size)
        x_widths, y_widths = np.asarray(x_widths, dtype=np.float64), np.asarray(y_widths, dtype=np.float64)
        if cell_volumes is None:
            volumes = x_widths[cell_i] * y_widths[cell_j]
        else:
            volumes = np.asarray(cell_volumes, dtype=np.float64).reshape(-1)
            if volumes.shape != cell_i.shape or not np.all(np.isfinite(volumes) & (volumes > 0.0)):
                raise ValueError(f'design region cell_volumes need one finite value > 0 per design cell '
                                 f'({cell_i.size}), got shape {volumes.shape}')
        self._area_shares = volumes / volumes.sum()   # fill fraction weights (cell areas / volumes)
        self._rows, self._cols, self._weights = _filter_entries(
            cell_i, cell_j, np.asarray(x_centres, dtype=np.float64), np.asarray(y_centres, dtype=np.float64),
            x_widths, y_widths, float(filter_radius), volumes)
        self.n_variables = self._n_rows = self.n_cells
        centres = (np.asarray(x_centres, dtype=np.float64), np.asarray(y_centres, dtype=np.float64))
        box_edges = []
        for index, axis_centres, widths in zip((cell_i, cell_j), centres, (x_widths, y_widths)):
            box = slice(int(index.min()), int(index.max()) + 1)
            lower, half = axis_centres[box], 0.5 * widths[box]
            box_edges.append(np.append(lower - half, lower[-1] + half[-1]))
        self.layout = DesignLayout(cell_i - cell_i.min(), cell_j - cell_j.min(), *box_edges, filter_radius,
                                   (self._rows, self._cols, self._weights))

    @classmethod
    def from_points(cls, centres, volumes, eps_min, eps_max, filter_radius=0.0, projection_beta=0.0,
                    projection_eta=0.5, penalty=1.0):
        """DesignMap of unstructured design cells (tetrahedra, triangles): centres (n, d) [m] (element centroids) and
        volumes (n,) > 0 weigh the conic filter (point_filter_entries) and the fill fraction; the rest as __init__."""
        self = cls.__new__(cls)
        self._set_settings(eps_min, eps_max, filter_radius, projection_beta, projection_eta, penalty)
        centres = np.asarray(centres, dtype=np.float64)
        volumes = np.asarray(volumes, dtype=np.float64).reshape(-1)
        if centres.ndim != 2 or centres.shape[0] == 0 or volumes.shape != (centres.shape[0],):
            raise ValueError(f'design region needs at least one cell: centres (n, d) and volumes (n,), got '
                             f'{centres.shape} and {volumes.shape}')
        if not (np.all(np.isfinite(centres)) and np.all(np.isfinite(volumes) & (volumes > 0.0))):
            raise ValueError('design region centres must be finite and volumes finite and > 0')
        self.n_cells = int(volumes.size)
        self._area_shares = volumes / volumes.sum()
        self._rows, self._cols, self._weights = point_filter_entries(centres, volumes, float(filter_radius))
        self.n_variables = self._n_rows = self.n_cells
        return self

    @classmethod
    def extruded(cls, positions, volumes, x_edges, y_edges, eps_min, eps_max, filter_radius=0.0, projection_beta=0.0,
                 projection_eta=0.5, penalty=1.0):
        """DesignMap of one density per column along the extruded axis, on any 3D mesh (what one lithography step
        makes): positions (n, 2) [m] of the cells' centres in the plane across the axis, volumes (n,) > 0 (fill
        fraction), and the edges of the planar grid whose cells are the columns (a tensor mesh: its own edges, so every
        cell of a column gets the same value; an unstructured one: column_edges). The densities are the columns holding
        a cell (one-pixel holes between them closed). A cell takes the planar conic filter of the columns evaluated at
        its own position; the transposed chain rule sums the gradient over the column. filter_radius [m] is a planar
        one."""
        self = cls.__new__(cls)
        self._set_settings(eps_min, eps_max, filter_radius, projection_beta, projection_eta, penalty)
        positions = np.asarray(positions, dtype=np.float64)
        volumes = np.asarray(volumes, dtype=np.float64).reshape(-1)
        edges = [np.asarray(axis_edges, dtype=np.float64) for axis_edges in (x_edges, y_edges)]
        if positions.ndim != 2 or positions.shape[0] == 0 or positions.shape[1] != 2 or volumes.shape != (
                positions.shape[0],):
            raise ValueError(f'extruded design region needs positions (n, 2) and volumes (n,), got {positions.shape} '
                             f'and {volumes.shape}')
        if not (np.all(np.isfinite(positions)) and np.all(np.isfinite(volumes) & (volumes > 0.0))):
            raise ValueError('design region positions must be finite and volumes finite and > 0')
        if any(axis_edges.ndim != 1 or axis_edges.size < 2 or not np.all(np.diff(axis_edges) > 0.0)
               for axis_edges in edges):
            raise ValueError('extruded design region: the column edges must increase')
        columns = []
        for values, axis_edges in zip(positions.T, edges):
            slack = 1e-9 * (axis_edges[-1] - axis_edges[0])
            if values.min() < axis_edges[0] - slack or values.max() > axis_edges[-1] + slack:
                raise ValueError('extruded design region: a cell centre lies outside the column grid')
            index = np.clip(np.searchsorted(axis_edges, values, side='right') - 1, 0, axis_edges.size - 2)
            columns.append(index)
        box = [slice(int(index.min()), int(index.max()) + 1) for index in columns]
        edges = [axis_edges[part.start:part.stop + 1] for axis_edges, part in zip(edges, box)]
        columns = [index - part.start for index, part in zip(columns, box)]
        occupied = np.zeros(tuple(axis_edges.size - 1 for axis_edges in edges), dtype=bool)
        occupied[tuple(columns)] = True
        if not occupied.all():
            from scipy.ndimage import binary_closing
            occupied |= binary_closing(np.pad(occupied, 1), np.ones((3, 3), dtype=bool))[1:-1, 1:-1]
        cell_i, cell_j = np.nonzero(occupied)
        widths = [np.diff(axis_edges) for axis_edges in edges]
        centres = [0.5 * (axis_edges[:-1] + axis_edges[1:]) for axis_edges in edges]
        areas = widths[0][cell_i] * widths[1][cell_j]
        radius = float(filter_radius)
        self.layout = DesignLayout(cell_i, cell_j, *edges, radius,
                                   _filter_entries(cell_i, cell_j, *centres, *widths, radius, areas))
        self.n_cells, self.n_variables = int(volumes.size), int(cell_i.size)
        self._area_shares = volumes / volumes.sum()
        # cells over one another share their filter row
        grain = 1e-6 * min(float(axis_widths.min()) for axis_widths in widths)
        _, first, expand = np.unique(np.round((positions - positions.min(axis=0)) / grain).astype(np.int64), axis=0,
                                     return_index=True, return_inverse=True)
        self._expand = expand.reshape(-1)
        self._n_rows = int(first.size)
        lookup = np.full(occupied.shape, -1, dtype=np.int64)
        lookup[cell_i, cell_j] = np.arange(cell_i.size)
        self._own_column = lookup[columns[0][first], columns[1][first]]
        self._rows, self._cols, self._weights = _column_entries(
            positions[first], np.column_stack([centres[0][cell_i], centres[1][cell_j]]), areas, radius,
            self._own_column)
        return self

    @classmethod
    def strips(cls, axis, cells, centres, volumes, edges, eps_min, eps_max, filter_radius=0.0, projection_beta=0.0,
               projection_eta=0.5, penalty=1.0):
        """DesignMap of a 2D cross-section with one density per column (what one etch step makes in a film): the strips
        follow one another along `axis` (0 or 1) and run the whole way across it. cells: (i, j) box-local indices of the
        design cells, centres: their (x, y) [m], volumes (n,), edges: (x, y) edges [m] of the region's box. An extruded
        map whose filter acts along the axis alone; cell_variable = the density of each cell."""
        across = 1 - axis
        edges, centres = list(edges), list(centres)
        edges[across] = np.asarray(edges[across])[[0, -1]]
        centres[across] = np.full(len(volumes), 0.5 * (edges[across][0] + edges[across][1]))
        self = cls.extruded(np.column_stack(centres), volumes, *edges, eps_min, eps_max, filter_radius,
                            projection_beta, projection_eta, penalty)
        layout = self.layout
        layout.strip_axis = axis
        strips = layout.cell_i if axis == 0 else layout.cell_j
        lookup = np.full(len(edges[axis]) - 1, -1, dtype=np.int64)
        first = int(np.searchsorted(edges[axis], (layout.x_edges, layout.y_edges)[axis][0]))   # the extruded map crops
        lookup[strips + first] = np.arange(self.n_variables)
        self.cell_variable = lookup[cells[axis]]
        return self

    def _set_settings(self, eps_min, eps_max, filter_radius, projection_beta, projection_eta, penalty):
        """Validated bounds, projection and penalty (filter_radius only checked: the constructors build the filter)."""
        for label, value in (('eps_min', eps_min), ('eps_max', eps_max), ('filter_radius', filter_radius),
                             ('projection_beta', projection_beta), ('projection_eta', projection_eta),
                             ('penalty', penalty)):
            if not math.isfinite(float(value)):
                raise ValueError(f'design region {label} must be finite, got {value!r}')
        if float(penalty) < 1.0:
            raise ValueError(f'design region penalty must be >= 1, got {penalty!r}')
        if float(projection_beta) < 0.0 or not 0.0 <= float(projection_eta) <= 1.0:
            raise ValueError(f'design region projection_beta must be >= 0 and projection_eta in [0, 1], got '
                             f'{projection_beta!r}, {projection_eta!r}')
        self.eps_min = float(eps_min)
        self.eps_max = float(eps_max)
        self.projection_beta = float(projection_beta)
        self.projection_eta = float(projection_eta)
        self.penalty = float(penalty)
        self.layout = None        # DesignLayout of a planar design (2D, extruded); None: free 3D densities
        self._expand = None       # extruded: row of the filter matrix of each cell (None: one row per cell)
        self._own_column = None   # extruded: the column holding each filter row's cells
        self.cell_variable = None   # strips: the density of each cell
        self.binary = None        # a finished design whose densities are its material, unfiltered (set_binary)

    @property
    def filter_entries(self) -> int:
        """Stored entries of the filter matrix (host int64 rows / cols + float64 weights: 24 B each)."""
        return int(self._weights.size)

    def filtered(self, density):
        """Filtered density rho_tilde = W rho per cell."""
        filtered = np.bincount(self._rows, self._weights * density[self._cols], minlength=self._n_rows)
        return filtered if self._expand is None else filtered[self._expand]

    def value_codes(self) -> tuple:
        """((n_cells,) int64 code per cell, number of codes): cells of one code always hold the same value (an extruded
        design: the cells over one another), so that many values describe the material."""
        return (np.arange(self.n_cells) if self._expand is None else self._expand), self._n_rows

    def _filter_transposed(self, cell_gradient):
        """W^T g: dF/d rho of a dF/d rho_tilde per cell."""
        if self._expand is not None:
            cell_gradient = np.bincount(self._expand, cell_gradient, minlength=self._n_rows)
        return np.bincount(self._cols, self._weights * cell_gradient[self._rows], minlength=self.n_variables)

    def set_binary(self, solid):
        """Fix a finished design: one bool per density, taken as it is (no filter, no projection) whenever these very
        densities are set; returns them (0 / 1). Any other densities map as before. Needs a planar design."""
        if self.layout is None:
            raise ValueError('a binary design needs a planar design region (2D or extruded)')
        solid = np.asarray(solid, dtype=bool)
        if solid.shape != (self.n_variables,):
            raise ValueError(f'binary design expects {self.n_variables} flags, got shape {solid.shape}')
        self.binary = solid.astype(np.float64)
        return self.binary.copy()

    def is_binary(self, density) -> bool:
        """Whether these densities are the set_binary design."""
        return self.binary is not None and np.array_equal(density, self.binary)

    def layout_density(self, density) -> tuple:
        """(values per layout cell, threshold) of the design as a drawing: solid where value >= threshold (the filtered
        densities and eta; a binary design: itself and 1/2). ValueError for free 3D densities."""
        if self.layout is None:
            raise ValueError('only a planar design region (2D or extruded) has a layout: a free 3D density cannot be '
                             'drawn as one mask')
        if self.is_binary(density):
            return self.binary, 0.5
        return self.layout.filtered(density), self.projection_eta

    def projected(self, filtered_density):
        """(rho_bar, d rho_bar / d rho_tilde) of the tanh projection; beta 0 = identity."""
        beta, eta = self.projection_beta, self.projection_eta
        if beta == 0.0:
            return filtered_density, np.ones_like(filtered_density)
        denominator = math.tanh(beta * eta) + math.tanh(beta * (1.0 - eta))
        steep = np.tanh(beta * (filtered_density - eta))
        return (math.tanh(beta * eta) + steep) / denominator, beta * (1.0 - steep ** 2) / denominator

    def projection_eta_slope(self, filtered_density):
        """d rho_bar / d eta of the tanh projection at fixed rho_tilde (0 without a projection, beta 0)."""
        beta, eta = self.projection_beta, self.projection_eta
        if beta == 0.0:
            return np.zeros_like(filtered_density)
        low, high = math.tanh(beta * eta), math.tanh(beta * (1.0 - eta))
        steep = np.tanh(beta * (filtered_density - eta))
        numerator, denominator = low + steep, low + high
        numerator_slope = beta * ((1.0 - low ** 2) - (1.0 - steep ** 2))
        denominator_slope = beta * ((1.0 - low ** 2) - (1.0 - high ** 2))
        return (numerator_slope * denominator - numerator * denominator_slope) / denominator ** 2

    def eta_gradient(self, density, eps_gradient) -> float:
        """dJ/d eta of a per-cell dJ/d eps at densities rho: the change of J per unit raise of the projection threshold
        over the whole region (> 0: J grows when the design erodes); NaN without a projection (beta 0, a binary
        design)."""
        if self.projection_beta == 0.0 or self.is_binary(density):
            return float('nan')   # eta has no meaning without a projection
        filtered = self.filtered(density)
        slope = self.projection_eta_slope(filtered) * self._interpolation_slope(self.projected(filtered)[0])
        return float(np.sum(eps_gradient * (self.eps_max - self.eps_min) * slope))

    def _interpolation_slope(self, physical):
        """d (rho_bar^p) / d rho_bar."""
        if self.penalty == 1.0:
            return np.ones_like(physical)
        return self.penalty * physical ** (self.penalty - 1.0)

    def fill_fraction(self, density) -> float:
        """Area-weighted mean rho_bar of the region (the material use a material_cost charges)."""
        return float(np.dot(self._area_shares, self.physical_density(density)))

    def fill_gradient(self, density):
        """d fill_fraction / d rho at densities rho (projection, then the transposed filter)."""
        return self.physical_gradient(density, self._area_shares)

    def physical_gradient(self, density, gradient):
        """dJ/d rho of a dJ/d rho_bar per cell at densities rho (projection, then the transposed filter)."""
        _, slope = self.projected(self.filtered(density))
        return self._filter_transposed(gradient * slope)

    def physical_eta_gradient(self, density, gradient) -> float:
        """dJ/d eta of a dJ/d rho_bar per cell (0 without a projection)."""
        return float(np.sum(gradient * self.projection_eta_slope(self.filtered(density))))

    def physical_density(self, density):
        """rho_bar (filtered, projected) per cell of densities rho; a binary design: its own 0 / 1."""
        if self.is_binary(density):
            columns = self.binary if self._own_column is None else self.binary[self._own_column]
            return columns.copy() if self._expand is None else columns[self._expand]
        return self.projected(self.filtered(density))[0]

    def permittivity(self, density):
        """value = eps_min + rho_bar^p (eps_max - eps_min) per design cell (the permittivity of the EM regions)."""
        physical = self.physical_density(density)
        interpolated = physical if self.penalty == 1.0 else physical ** self.penalty
        return self.eps_min + interpolated * (self.eps_max - self.eps_min)

    def density_gradient(self, density, eps_gradient):
        """dJ/d rho of a per-cell dJ/d value at densities rho (interpolation, projection, then the transposed
        filter); of the filtered design, so meaningless for a binary one."""
        physical, slope = self.projected(self.filtered(density))
        filtered_gradient = eps_gradient * (self.eps_max - self.eps_min) * slope * self._interpolation_slope(physical)
        return self._filter_transposed(filtered_gradient)


class DesignRegion:
    """One design_region of an FDFDPhysics / EMEPhysics / NLFD or diffusion physics: window cells of a mask, its
    DesignMap, the densities (host float64) written as values into `array_names`, and the per-iteration history the
    optimization study records; bound_names name the map bounds in the result (EM: eps_min, eps_max); cell_volumes a
    physical-window array of cell volumes (None: planar areas; an (r, z) physics passes its ring volumes); extrude_axis
    'x' | 'y': one density per row / column of cells along that axis (DesignMap.strips); mixture (EM: physics.em.
    design_mixture.MaterialMixture): the region mixes two whole materials (arrays, loss, poles) in place of the two
    numbers."""

    has_outline = False   # True: the variables are outline parameters (core.shape_map), not densities
    plane = (0, 1)        # grid axes (first, second) of the planar layout; 3D: across the extruded axis
    mixture = None        # of a region whose two materials differ in more than one real number
    lengths_refusal = ''  # why the study's minimum width / gap cannot act on this kind of region ('': they can)

    def __init__(self, domain, mask, array_names, eps_min, eps_max, initial_density=0.5, filter_radius=0.0,
                 projection_beta=0.0, projection_eta=0.5, objective_unit='W/m', penalty=1.0,
                 bound_names=('eps_min', 'eps_max'), material_cost=0.0, cell_volumes=None, extrude_axis=None,
                 mixture=None):
        initial_density = float(initial_density)
        if not 0.0 <= initial_density <= 1.0:
            raise ValueError(f'design region initial_density must be in [0, 1], got {initial_density!r}')
        if extrude_axis not in (None, 'x', 'y'):
            raise ValueError(f"design region extrude_axis must be 'x', 'y' or None, got {extrude_axis!r}")
        if mixture is not None:   # the map then gives the share of the density 1 material
            if penalty != 1.0:
                raise ValueError('a design region between two materials needs penalty 1')
            eps_min, eps_max = 0.0, 1.0
        self._xp = domain.xp
        window = domain.physical_window()
        window_mask = np.zeros(mask.shape, dtype=bool)
        window_mask[window] = to_host(mask[window])   # one transfer at build (gpu)
        cell_i, cell_j = np.nonzero(window_mask)
        if cell_i.size == 0:
            raise ValueError('design region selects no cell of the physical window')
        self.box = (slice(int(cell_i.min()), int(cell_i.max()) + 1), slice(int(cell_j.min()), int(cell_j.max()) + 1))
        self.host_mask = window_mask[self.box].copy()   # numpy bool, box-shaped; C order = the density order
        self.box_mask = self._xp.asarray(self.host_mask)   # run-backend bool, box-shaped
        self.objective_unit = str(objective_unit)   # unit of J in the result: 'W/m' (FDFD), '1' (em_eme fractions)
        self.bound_names = tuple(bound_names)
        material_cost = float(material_cost)
        if not (math.isfinite(material_cost) and material_cost >= 0.0):
            raise ValueError(f'design region material_cost must be finite and >= 0, got {material_cost!r}')
        # J charge per unit fill fraction (objective_unit): the optimization study maximises J - cost x fill
        self.material_cost = material_cost
        self.array_names = tuple(array_names) if mixture is None else mixture.array_names
        self.n_cells = int(cell_i.size)
        x_centres, y_centres = domain.cell_centers()
        x_widths, y_widths = domain.cell_widths()
        design_volumes = (None if cell_volumes is None else np.asarray(to_host(cell_volumes), dtype=np.float64)[
            cell_i - window[0].start, cell_j - window[1].start])
        self._cell_edges = domain.cell_edges()[:2]
        if extrude_axis is None:
            self.map = DesignMap(cell_i, cell_j, x_centres, y_centres, x_widths, y_widths, eps_min, eps_max,
                                 filter_radius, projection_beta, projection_eta, penalty, cell_volumes=design_volumes)
        else:
            self.map = DesignMap.strips(
                1 if extrude_axis == 'x' else 0, (cell_i - self.box[0].start, cell_j - self.box[1].start),
                (np.asarray(x_centres)[cell_i], np.asarray(y_centres)[cell_j]),
                np.asarray(x_widths)[cell_i] * np.asarray(y_widths)[cell_j] if design_volumes is None
                else design_volumes,
                [edges[part.start:part.stop + 1] for edges, part in zip(self._cell_edges, self.box)],
                eps_min, eps_max, filter_radius, projection_beta, projection_eta, penalty)
        self.length_check = None   # length_scale.measure_lengths of the finished design (the study's check)
        self.mirrors = None        # length_scale.measure_lengths mirrors: the model's mirror planes (the study's)
        self.density = np.full(self.n_variables, initial_density)
        self.history = []   # (iteration, objective J [W/m], grayness) per recorded iterate
        # dJ/d eta of the last optimization evaluation at the nominal threshold (NaN until one): J's fabrication
        # sensitivity to a uniform erosion (eta up) or dilation (eta down) of the region
        self.eta_sensitivity = float('nan')
        self._materials = domain.materials
        if mixture is not None:
            self.mixture = mixture
            mixture.attach(self, domain.materials)

    @property
    def bounds(self) -> tuple:
        """(value at density 0, at density 1): a mixture's are the real permittivities at its reference frequency."""
        return (self.map.eps_min, self.map.eps_max) if self.mixture is None else self.mixture.bounds()

    @property
    def n_variables(self) -> int:
        """Densities of the region: one per design cell, one per column of an extruded design."""
        return self.map.n_variables

    def overlaps(self, other) -> bool:
        """True when both regions write a common array on a common cell (of one MaterialGrid: other meshes never)."""
        if self._materials is not other._materials or not set(self.array_names).intersection(other.array_names):
            return False
        return self.shares_cells(other)

    @property
    def kept_arrays(self) -> tuple:
        """The arrays nothing else may write on the design cells after the build (the next write() would not know)."""
        return self.array_names

    def repainted_by(self, materials, names, mask) -> bool:
        """True when writing the arrays `names` of a MaterialGrid under `mask` (its shape, run backend) would replace
        values of the design."""
        return (self._materials is materials and not set(names).isdisjoint(self.kept_arrays)
                and bool((mask[self.box] & self.box_mask).any()))

    def shares_cells(self, other) -> bool:
        """True when both planar regions (of one grid) hold a common cell."""
        start = [max(mine.start, theirs.start) for mine, theirs in zip(self.box, other.box)]
        stop = [min(mine.stop, theirs.stop) for mine, theirs in zip(self.box, other.box)]
        if any(lo >= hi for lo, hi in zip(start, stop)):
            return False
        mine = self.host_mask[start[0] - self.box[0].start:stop[0] - self.box[0].start,
                              start[1] - self.box[1].start:stop[1] - self.box[1].start]
        theirs = other.host_mask[start[0] - other.box[0].start:stop[0] - other.box[0].start,
                                 start[1] - other.box[1].start:stop[1] - other.box[1].start]
        return bool((mine & theirs).any())

    def _box_values(self, values):
        """Run-backend float32 box array holding `values` (one per design cell) on the mask, 0 elsewhere (one
        transfer on the gpu)."""
        box_values = np.zeros(self.host_mask.shape, dtype=DTYPE)
        box_values[self.host_mask] = values
        return self._xp.asarray(box_values)

    def write(self):
        """Write the values of the current densities into the arrays of array_names on the design cells (the caller
        calls materials_changed)."""
        values = self.map.permittivity(self.density)
        if self.mixture is not None:
            self.mixture.write(values)
            return
        box_values = self._box_values(values)
        for name in self.array_names:
            self._materials.assign_window(name, self.box, self.box_mask, box_values)

    def gather_gradient(self, cell_gradients):
        """Host dJ/d value per design cell of the cell_gradients of one sensitivity: the sum over array_names, for a
        mixture dJ/d share (MIXTURE_GRADIENT); ValueError when the solver does not give that one."""
        if self.mixture is not None:
            if not cell_gradients:
                return np.zeros(self.n_cells)
            if MIXTURE_GRADIENT not in cell_gradients:
                raise ValueError('a design region mixes two materials (or varies sigma_e), but another physics of this '
                                 'optimization on its mesh has no gradient for that: give its two permittivities only')
            return self.gather(cell_gradients[MIXTURE_GRADIENT])
        total = np.zeros(self.n_cells)
        for name, values in cell_gradients.items():
            if name in self.array_names:
                total += self.gather(values)
        return total

    def set_density(self, density):
        """Store densities rho (copied, n_variables) and write their eps."""
        density = np.array(density, dtype=np.float64)
        if density.shape != (self.n_variables,):
            raise ValueError(f'design region expects {self.n_variables} densities, got shape {density.shape}')
        self.density = density
        self.write()

    def set_projection_beta(self, beta):
        """Change the projection steepness (optimization beta continuation); the next set_density writes its eps."""
        beta = float(beta)
        if not (math.isfinite(beta) and beta >= 0.0):
            raise ValueError(f'design region projection_beta must be finite and >= 0, got {beta!r}')
        self.map.projection_beta = beta

    def set_projection_eta(self, eta):
        """Change the projection threshold (robust optimization scenarios); the next set_density writes its eps."""
        eta = float(eta)
        if not 0.0 <= eta <= 1.0:
            raise ValueError(f'design region projection_eta must be in [0, 1], got {eta!r}')
        self.map.projection_eta = eta

    def set_scenario(self, nominal_eta, sign, eta_shift, edge_shift):
        """The fabrication scenario the next set_density writes: sign 1 eroded, -1 dilated, 0 nominal (densities: by the
        projection threshold; edge_shift [m] moves the edges of an outline region instead)."""
        self.set_projection_eta(nominal_eta + sign * eta_shift)

    def record_sensitivity(self, eps_gradient):
        """Keep the fabrication sensitivity of a nominal evaluation (dJ/d eps per design cell)."""
        self.eta_sensitivity = self.eta_gradient(eps_gradient)

    def gather(self, cell_values):
        """Host float64 values of a full-grid run-backend array on the design cells (density order)."""
        return to_host(cell_values[self.box])[self.host_mask].astype(np.float64)

    def density_gradient(self, eps_gradient):
        """dJ/d rho of a dJ/d eps per design cell at the current densities."""
        return self.map.density_gradient(self.density, eps_gradient)

    def eta_gradient(self, eps_gradient) -> float:
        """dJ/d eta (projection threshold of the whole region) of a dJ/d eps per design cell at the current densities."""
        return self.map.eta_gradient(self.density, eps_gradient)

    def cost_terms(self):
        """(material_cost x fill fraction, its dJ/d rho or None at cost 0) at the current densities and threshold."""
        if self.material_cost == 0.0:
            return 0.0, None
        return (self.material_cost * self.map.fill_fraction(self.density),
                self.material_cost * self.map.fill_gradient(self.density))

    def physical_density(self):
        """Host rho_bar (filtered, projected) of the current densities."""
        return self.map.physical_density(self.density)

    def _surroundings(self, margin):
        """(x edges, y edges [m], bool solid) of the grid within margin [m] of the region's box, solid = the material
        array nearer the density 1 value than the density 0 one (one transfer)."""
        spans = []
        for edges, part in zip(self._cell_edges, self.box):
            start = int(np.searchsorted(edges, edges[part.start] - margin, side='right')) - 1
            stop = int(np.searchsorted(edges, edges[part.stop] + margin, side='left'))
            spans.append(slice(max(start, 0), min(stop, edges.size - 1)))
        if self.mixture is None:
            values = to_host(self._materials.device_array(self.array_names[0], tuple(spans)))
        else:
            values = self.mixture.surrounding_permittivity(tuple(spans))
        return (*(edges[span.start:span.stop + 1] for edges, span in zip(self._cell_edges, spans)),
                self._is_solid(values))

    def _is_solid(self, values):
        """bool: material values nearer the density 1 value than the density 0 one."""
        lower, upper = self.bounds
        return np.abs(values - upper) < np.abs(values - lower)

    def measure_lengths(self, minimum_width=0.0, minimum_gap=0.0) -> dict:
        """core.length_scale.measure_lengths of the current design among the fixed structure around it."""
        from .length_scale import measure_lengths, search_margin
        values, threshold = self.map.layout_density(self.density)
        return measure_lengths(self.map.layout, values, threshold, minimum_width, minimum_gap,
                               self._surroundings(search_margin(minimum_width, minimum_gap)), self.mirrors)

    def cleaned_densities(self, minimum_width=0.0, minimum_gap=0.0):
        """The 0 / 1 densities of the current design with the lengths enforced (core.length_scale.cleaned_design), fixed
        as the map's binary design: set_density of them writes exactly that structure."""
        from .length_scale import cleaned_design, search_margin
        values, threshold = self.map.layout_density(self.density)
        return self.map.set_binary(cleaned_design(
            self.map.layout, values, threshold, minimum_width, minimum_gap,
            self._surroundings(search_margin(minimum_width, minimum_gap)), self.mirrors))

    def layout_result(self) -> dict:
        """DesignLayout.result of the current design (planar regions; ValueError for free 3D densities)."""
        return self.map.layout.result(*self.map.layout_density(self.density))

    def paint_density(self, cell_array):
        """Write rho_bar into a full-grid run-backend float32 array on the design cells."""
        self._xp.copyto(cell_array[self.box], self._box_values(self.physical_density()), where=self.box_mask)

    def record(self, iteration, objective):
        """Append (iteration, J [objective_unit], grayness = mean 4 rho_bar (1 - rho_bar)) to the history."""
        physical = self.physical_density()
        self.history.append((int(iteration), float(objective), float(np.mean(4.0 * physical * (1.0 - physical)))))


class ElementDesignRegion(DesignRegion):
    """DesignRegion of a per-element MaterialGrid (one value per element of an unstructured mesh: em_fdfd_3d on
    tetrahedra): the design cells are the elements of a bool (n_elements,) run-backend mask, centres (n_elements, d)
    [m] and volumes (n_elements,) [m^3] of every element (host) weigh the conic filter (DesignMap.from_points, k-d tree
    pairs within filter_radius) and the fill fraction; the box is one element index range. extruded (3D): one density
    per column along z (DesignMap.extruded on column_edges). Everything else (write, gather, chain rule, history) as
    DesignRegion."""

    def __init__(self, domain, mask, array_names, centres, volumes, eps_min, eps_max, initial_density=0.5,
                 filter_radius=0.0, projection_beta=0.0, projection_eta=0.5, objective_unit='W', penalty=1.0,
                 bound_names=('eps_min', 'eps_max'), material_cost=0.0, extruded=False):
        initial_density = float(initial_density)
        if not 0.0 <= initial_density <= 1.0:
            raise ValueError(f'design region initial_density must be in [0, 1], got {initial_density!r}')
        self._xp = domain.xp
        host = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        n_elements = int(domain.materials.shape[0])
        if host.shape != (n_elements,) or len(domain.materials.shape) != 1:
            raise ValueError(f'element design region: the mask needs one bool per element ({n_elements}) of a '
                             f'per-element MaterialGrid, got shape {host.shape}')
        elements = np.flatnonzero(host)
        if elements.size == 0:
            raise ValueError('design region selects no element')
        self.elements = elements                                  # int64 ascending: the density order
        self.box = (slice(int(elements[0]), int(elements[-1]) + 1),)
        self.host_mask = host[self.box].copy()
        self.box_mask = self._xp.asarray(self.host_mask)
        self.objective_unit = str(objective_unit)
        self.bound_names = tuple(bound_names)
        material_cost = float(material_cost)
        if not (math.isfinite(material_cost) and material_cost >= 0.0):
            raise ValueError(f'design region material_cost must be finite and >= 0, got {material_cost!r}')
        self.material_cost = material_cost
        self.array_names = tuple(array_names)
        self.n_cells = int(elements.size)
        centres = np.asarray(centres, dtype=np.float64)
        volumes = np.asarray(volumes, dtype=np.float64).reshape(-1)
        if centres.shape[0] != n_elements or volumes.shape != (n_elements,):
            raise ValueError(f'element design region: centres {centres.shape} / volumes {volumes.shape} need one row '
                             f'per element ({n_elements})')
        settings = (eps_min, eps_max, filter_radius, projection_beta, projection_eta, penalty)
        if extruded:
            if centres.shape[1] != 3:
                raise ValueError(f'an extruded design region needs 3D elements, got centres {centres.shape}')
            plane, own_volumes = centres[elements, :2], volumes[elements]
            self.map = DesignMap.extruded(plane, own_volumes, *column_edges(plane, own_volumes), *settings)
            self._centres = centres   # all elements: the structure around the design (measure_lengths)
        else:
            self.map = DesignMap.from_points(centres[elements], volumes[elements], *settings)
        self.length_check = self.mirrors = None
        self.density = np.full(self.n_variables, initial_density)
        self.history = []
        self.eta_sensitivity = float('nan')
        self._materials = domain.materials

    def overlaps(self, other) -> bool:
        """True when both regions write a common array on a common element of one MaterialGrid."""
        if self._materials is not other._materials or not set(self.array_names).intersection(other.array_names):
            return False
        mine = getattr(self, 'elements', None)
        theirs = getattr(other, 'elements', None)
        if theirs is None:
            raise TypeError('an element design region overlaps only element design regions of its MaterialGrid')
        return bool(np.intersect1d(mine, theirs, assume_unique=True).size)

    def _surroundings(self, margin):
        """As DesignRegion._surroundings on the column grid continued by margin: every column takes the element of the
        design's height range whose centroid lies nearest in the plane (sharp within about an element)."""
        from scipy.spatial import cKDTree
        height = self._centres[:, 2]
        design = height[self.elements]
        level = np.flatnonzero((height >= design.min()) & (height <= design.max()))
        edges = []
        for axis_edges in (self.map.layout.x_edges, self.map.layout.y_edges):
            pitch = axis_edges[1] - axis_edges[0]
            count = math.ceil(margin / pitch)
            edges.append(axis_edges[0] + pitch * np.arange(-count, axis_edges.size + count))
        x_grid, y_grid = np.meshgrid(*(0.5 * (values[:-1] + values[1:]) for values in edges), indexing='ij')
        nearest = level[cKDTree(self._centres[level, :2]).query(np.column_stack([x_grid.ravel(), y_grid.ravel()]))[1]]
        values = to_host(self._materials.device_array(self.array_names[0]))[nearest]
        return (*edges, self._is_solid(values).reshape(x_grid.shape))

    def layout_result(self) -> dict:
        return self.map.layout.result(*self.map.layout_density(self.density), extruded=True)


class TensorDesignRegion3D(DesignRegion):
    """DesignRegion on the cells of a Domain3D (em_fdtd_3d): the design cells are the window cells of the union of parts
    [(window slices, bool mask cropped to them)] (the model's 3D object masks). Free densities take the conic filter
    over the cell centres (DesignMap.from_points), extruded ones one density per grid column across `plane` = the two
    grid axes of the mask, in the layout's order ((0, 1): columns along z; (2, 0): along y, the layout's first axis is
    z), by DesignMap.extruded on the grid's own edges. Everything else (write, chain rule, history) as DesignRegion;
    gather also takes an object whose [box] gives the values of the region's box alone."""

    def __init__(self, domain, parts, array_names, eps_min, eps_max, initial_density=0.5, filter_radius=0.0,
                 projection_beta=0.0, projection_eta=0.5, objective_unit='1', extruded=False, plane=(0, 1)):
        if len(set(plane)) != 2 or not set(plane) <= {0, 1, 2}:
            raise ValueError(f'design region plane needs two different axes of 0, 1, 2, got {plane!r}')
        self.plane = tuple(plane)
        initial_density = float(initial_density)
        if not 0.0 <= initial_density <= 1.0:
            raise ValueError(f'design region initial_density must be in [0, 1], got {initial_density!r}')
        self._xp = domain.xp
        cells = self._window_cells(domain, parts)
        self.box = tuple(slice(int(index.min()), int(index.max()) + 1) for index in cells)
        self.host_mask = np.zeros(tuple(part.stop - part.start for part in self.box), dtype=bool)
        self.host_mask[tuple(index - part.start for index, part in zip(cells, self.box))] = True
        cells = [index + part.start for index, part in zip(np.nonzero(self.host_mask), self.box)]   # density order
        self.box_mask = self._xp.asarray(self.host_mask)
        self.objective_unit = str(objective_unit)
        self.bound_names = ('eps_min', 'eps_max')
        self.material_cost = 0.0
        self.array_names = tuple(array_names)
        self.n_cells = int(cells[0].size)
        centres = [np.asarray(values)[index] for values, index in zip(domain.cell_centers(), cells)]
        volumes = math.prod(np.asarray(values)[index] for values, index in zip(domain.cell_widths(), cells))
        settings = (eps_min, eps_max, filter_radius, projection_beta, projection_eta)
        self._cell_edges = domain.cell_edges()
        if extruded:
            self.map = DesignMap.extruded(np.column_stack([centres[axis] for axis in self.plane]), volumes,
                                          *(self._cell_edges[axis] for axis in self.plane), *settings)
        else:
            self.map = DesignMap.from_points(np.column_stack(centres), volumes, *settings)
        self.length_check = self.mirrors = None
        self.density = np.full(self.n_variables, initial_density)
        self.history = []
        self.eta_sensitivity = float('nan')
        self._materials = domain.materials

    @staticmethod
    def _window_cells(domain, parts) -> list:
        """Per axis the grid indices of the parts' cells inside the physical window (one transfer per part)."""
        found = [[], [], []]
        for window, mask in parts:
            overlap = [slice(max(part.start, inner.start), min(part.stop, inner.stop))
                       for part, inner in zip(window, domain.physical_window())]
            if any(part.stop <= part.start for part in overlap):
                continue
            local = tuple(slice(part.start - outer.start, part.stop - outer.start)
                          for part, outer in zip(overlap, window))
            for rows, index, part in zip(found, np.nonzero(np.asarray(to_host(mask[local]), dtype=bool)), overlap):
                rows.append(index + part.start)
        cells = [np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64) for rows in found]
        if cells[0].size == 0:
            raise ValueError('design region selects no cell of the physical window')
        return cells

    def overlaps(self, other) -> bool:
        if self._materials is not other._materials or not set(self.array_names).intersection(other.array_names):
            return False
        start = [max(mine.start, theirs.start) for mine, theirs in zip(self.box, other.box)]
        stop = [min(mine.stop, theirs.stop) for mine, theirs in zip(self.box, other.box)]
        if any(lo >= hi for lo, hi in zip(start, stop)):
            return False
        mine, theirs = (region.host_mask[tuple(slice(lo - part.start, hi - part.start)
                                               for lo, hi, part in zip(start, stop, region.box))]
                        for region in (self, other))
        return bool((mine & theirs).any())

    def _surroundings(self, margin):
        """As DesignRegion._surroundings, on the grid layer at mid height of the design."""
        height = ({0, 1, 2} - set(self.plane)).pop()
        cells = [None] * 3
        cells[height] = (self.box[height].start + self.box[height].stop - 1) // 2
        for axis in self.plane:
            edges, part = self._cell_edges[axis], self.box[axis]
            start = int(np.searchsorted(edges, edges[part.start] - margin, side='right')) - 1
            stop = int(np.searchsorted(edges, edges[part.stop] + margin, side='left'))
            cells[axis] = slice(max(start, 0), min(stop, edges.size - 1))
        values = to_host(self._materials.device_array(self.array_names[0], tuple(cells)))
        if self.plane[0] > self.plane[1]:   # the array keeps the grid's axis order
            values = values.T
        return (*(self._cell_edges[axis][cells[axis].start:cells[axis].stop + 1] for axis in self.plane),
                self._is_solid(values))

    def layout_result(self) -> dict:
        """DesignLayout.result plus plane: the letters of the mask's two axes, first axis first ('xy', 'zx')."""
        return {**self.map.layout.result(*self.map.layout_density(self.density), extruded=True),
                'plane': ''.join('xyz'[axis] for axis in self.plane)}


def paint_regions(regions, shape, xp):
    """float32 `shape` array of the projected density rho_bar of every DesignRegion, 0 elsewhere (fresh array): the
    design_density() of the FDFD, EME and NLFD physics."""
    density = xp.zeros(shape, dtype=DTYPE)
    for region in regions:
        region.paint_density(density)
    return density


def design_region_result(region) -> dict:
    """'xy' result of the recorded iterates versus iteration (0 = initial design): series objective [region
    objective_unit] and grayness [1]; extras of the current design (eta_sensitivity [objective_unit] = dJ/d eta of
    the last optimization evaluation, NaN without one). A planar region adds layout (DesignLayout.result: the design as
    a drawing, read by the fab export) and, once the study measured it, minimum_width, minimum_gap, required_width,
    required_gap, length_resolution [m], lengths_passed, n_length_violations and length_violations
    (length_scale.measure_lengths). Never raises: without an iterate one point + note."""
    physical = region.physical_density()
    grayness_now = float(np.mean(4.0 * physical * (1.0 - physical)))
    history = region.history or [(0, float('nan'), grayness_now)]
    iterations, objectives, grayness = (np.array(column, dtype=np.float64) for column in zip(*history))
    note = '' if region.history else 'no iteration recorded: only an optimization study records J'
    extras = {}
    if region.map.layout is not None:
        extras['layout'] = region.layout_result()
        extras['n_variables'] = region.n_variables
    if region.mixture is not None:
        extras.update(region.mixture.result())
    if region.length_check is not None:
        extras.update({key: region.length_check[key] for key in ('minimum_width', 'minimum_gap', 'required_width',
                                                                 'required_gap')},
                      length_resolution=region.length_check['resolution'],
                      lengths_passed=region.length_check['passed'],
                      n_length_violations=region.length_check['n_violations'],
                      length_violations=region.length_check['violations'])
    return {'kind': 'xy', 'x': iterations, 'x_label': 'Iteration', 'x_unit': '1', 'y_label': 'Objective J',
            'series': {'objective': objectives, 'grayness': grayness},
            'series_units': {'objective': region.objective_unit, 'grayness': '1'}, 'n_cells': region.n_cells,
            **dict(zip(region.bound_names, region.bounds)),
            'mean_density': float(physical.mean()), 'final_grayness': grayness_now,
            'eta_sensitivity': region.eta_sensitivity, 'fill_fraction': region.map.fill_fraction(region.density),
            'note': note, **extras}
