"""Density design regions of the optimization study (C7): rho in [0, 1] per design cell -> area-weighted conic filter
-> tanh projection -> value = v_min + rho_bar^p (v_max - v_min) (a permittivity for the EM physics, p = 1; a conductivity
for the diffusion physics, SIMP p >= 1), and the transposed chain rule of a dJ/d value per cell. DesignMap is host numpy
only; DesignRegion keeps the cropped run-backend mask and writes the material arrays; ElementDesignRegion is its twin
on a per-element MaterialGrid (tetrahedra: the filter over element centroids, DesignMap.from_points)."""
import math

import numpy as np

from .backend import to_host
from .constants import DTYPE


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


class DesignMap:
    """Host map of design densities rho (float64, one per design cell (cell_i[k], cell_j[k]) of the 1D centre / width
    arrays) to the material value (eps_min / eps_max name the bounds whatever the property), and of a per-cell dJ/d
    value back to dJ/d rho; penalty p >= 1 interpolates rho_bar^p (SIMP; 1 = linear, the EM map); cell_volumes (one per
    design cell; None = planar areas) weight the filter and the fill fraction ((r, z): ring volumes)."""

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

    @property
    def filter_entries(self) -> int:
        """Stored entries of the filter matrix (host int64 rows / cols + float64 weights: 24 B each)."""
        return int(self._weights.size)

    def filtered(self, density):
        """Filtered density rho_tilde = W rho."""
        return np.bincount(self._rows, self._weights * density[self._cols], minlength=self.n_cells)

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
        over the whole region (> 0: J grows when the design erodes); NaN without a projection (beta 0)."""
        if self.projection_beta == 0.0:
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
        _, slope = self.projected(self.filtered(density))
        filtered_gradient = self._area_shares * slope
        return np.bincount(self._cols, self._weights * filtered_gradient[self._rows], minlength=self.n_cells)

    def physical_density(self, density):
        """rho_bar (filtered, projected) of densities rho."""
        return self.projected(self.filtered(density))[0]

    def permittivity(self, density):
        """value = eps_min + rho_bar^p (eps_max - eps_min) per design cell (the permittivity of the EM regions)."""
        physical = self.physical_density(density)
        interpolated = physical if self.penalty == 1.0 else physical ** self.penalty
        return self.eps_min + interpolated * (self.eps_max - self.eps_min)

    def density_gradient(self, density, eps_gradient):
        """dJ/d rho of a per-cell dJ/d value at densities rho (interpolation, projection, then the transposed
        filter)."""
        physical, slope = self.projected(self.filtered(density))
        filtered_gradient = eps_gradient * (self.eps_max - self.eps_min) * slope * self._interpolation_slope(physical)
        return np.bincount(self._cols, self._weights * filtered_gradient[self._rows], minlength=self.n_cells)


class DesignRegion:
    """One design_region of an FDFDPhysics / EMEPhysics / NLFD or diffusion physics: window cells of a mask, its
    DesignMap, the densities (host float64) written as values into `array_names`, and the per-iteration history the
    optimization study records; bound_names name the map bounds in the result (EM: eps_min, eps_max); cell_volumes a
    physical-window array of cell volumes (None: planar areas; an (r, z) physics passes its ring volumes)."""

    def __init__(self, domain, mask, array_names, eps_min, eps_max, initial_density=0.5, filter_radius=0.0,
                 projection_beta=0.0, projection_eta=0.5, objective_unit='W/m', penalty=1.0,
                 bound_names=('eps_min', 'eps_max'), material_cost=0.0, cell_volumes=None):
        initial_density = float(initial_density)
        if not 0.0 <= initial_density <= 1.0:
            raise ValueError(f'design region initial_density must be in [0, 1], got {initial_density!r}')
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
        self.array_names = tuple(array_names)
        self.n_cells = int(cell_i.size)
        x_centres, y_centres = domain.cell_centers()
        x_widths, y_widths = domain.cell_widths()
        design_volumes = (None if cell_volumes is None else np.asarray(to_host(cell_volumes), dtype=np.float64)[
            cell_i - window[0].start, cell_j - window[1].start])
        self.map = DesignMap(cell_i, cell_j, x_centres, y_centres, x_widths, y_widths, eps_min, eps_max,
                             filter_radius, projection_beta, projection_eta, penalty, cell_volumes=design_volumes)
        self.density = np.full(self.n_cells, initial_density)
        self.history = []   # (iteration, objective J [W/m], grayness) per recorded iterate
        # dJ/d eta of the last optimization evaluation at the nominal threshold (NaN until one): J's fabrication
        # sensitivity to a uniform erosion (eta up) or dilation (eta down) of the region
        self.eta_sensitivity = float('nan')
        self._materials = domain.materials

    def overlaps(self, other) -> bool:
        """True when both regions write a common array on a common cell (of one MaterialGrid: other meshes never)."""
        if self._materials is not other._materials or not set(self.array_names).intersection(other.array_names):
            return False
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
        """Write eps of the current densities into every array of array_names on the design cells (the caller calls
        materials_changed)."""
        box_values = self._box_values(self.map.permittivity(self.density))
        for name in self.array_names:
            self._materials.assign_window(name, self.box, self.box_mask, box_values)

    def set_density(self, density):
        """Store densities rho (copied, one per design cell) and write their eps."""
        density = np.array(density, dtype=np.float64)
        if density.shape != (self.n_cells,):
            raise ValueError(f'design region expects {self.n_cells} densities, got shape {density.shape}')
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
    pairs within filter_radius) and the fill fraction; the box is one element index range. Everything else (write,
    gather, chain rule, history) as DesignRegion."""

    def __init__(self, domain, mask, array_names, centres, volumes, eps_min, eps_max, initial_density=0.5,
                 filter_radius=0.0, projection_beta=0.0, projection_eta=0.5, objective_unit='W', penalty=1.0,
                 bound_names=('eps_min', 'eps_max'), material_cost=0.0):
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
        self.map = DesignMap.from_points(centres[elements], volumes[elements], eps_min, eps_max, filter_radius,
                                         projection_beta, projection_eta, penalty)
        self.density = np.full(self.n_cells, initial_density)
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
    the last optimization evaluation, NaN without one). Never raises: without an iterate one point + note."""
    physical = region.physical_density()
    grayness_now = float(np.mean(4.0 * physical * (1.0 - physical)))
    history = region.history or [(0, float('nan'), grayness_now)]
    iterations, objectives, grayness = (np.array(column, dtype=np.float64) for column in zip(*history))
    note = '' if region.history else 'no iteration recorded: only an optimization study records J'
    return {'kind': 'xy', 'x': iterations, 'x_label': 'Iteration', 'x_unit': '1', 'y_label': 'Objective J',
            'series': {'objective': objectives, 'grayness': grayness},
            'series_units': {'objective': region.objective_unit, 'grayness': '1'}, 'n_cells': region.n_cells,
            region.bound_names[0]: region.map.eps_min, region.bound_names[1]: region.map.eps_max,
            'mean_density': float(physical.mean()), 'final_grayness': grayness_now,
            'eta_sensitivity': region.eta_sensitivity, 'fill_fraction': region.map.fill_fraction(region.density),
            'note': note}
