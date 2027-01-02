"""Shape design regions of the optimization study: a polygon outline whose vertices follow a few parameters -> the exact
area share of every design cell inside it -> value = v_min + share (v_max - v_min), and the closed-form chain rule of a
dJ/d value per cell back to those parameters. The variables are the parameters' positions between their bounds (0 =
lower, 1 = upper). ShapeMap answers what the regions, the study and DesignIndex3D ask of a design_density.DesignMap;
ShapeRegion / ShapeRegion3D are the regions of a 2D and of an extruded 3D tensor mesh. Host numpy."""
# The area of cell c changes with the outline by dA_c = integral over the outline inside c of n . dv ds (n = outward
# normal), and v is linear along an edge: every edge is cut at the grid lines and each piece adds two weights, one per
# end vertex, to its cell. An edge that crosses a grid line passes smoothly from one cell to the next; only an edge
# parallel to an axis that lies on a grid line has a kink there (the cells on its two sides have unequal gradients), and
# gets the mean of the two one-sided derivatives.
import math

import numpy as np

from .design_density import DesignRegion, TensorDesignRegion3D

_SHARE_SLACK = 1e-6       # area shares outside [0, 1] by more than this: the outline is not a simple polygon
_ON_LINE = 1e-9           # an edge this close to a grid line [smallest cell] lies on it (coordinates carry round-off)
_COMPLEX_STEP = 1e-20     # relative step of the complex-step derivative of the mitred corners (exact to round-off)
_MITRE_LIMIT = 5.0        # longest corner shift per edge shift: 1 / sin(half the corner angle), 23 degrees


# ---- polygon on a grid ----
def signed_area(ring) -> float:
    """Area [m^2] of the closed ring (n, 2), > 0 when it runs counter-clockwise."""
    centred = ring - ring.mean(axis=0)
    following = np.roll(centred, -1, axis=0)
    return 0.5 * float(np.sum(centred[:, 0] * following[:, 1] - following[:, 0] * centred[:, 1]))


def _pieces(ring, x_edges, y_edges):
    """(edge, t0, t1, midpoints (k, 2)) of the outline cut at every grid line: piece k is the part t0 .. t1 (shares of
    the edge from vertex `edge` to the next) and lies in one cell (or outside the grid)."""
    count = len(ring)
    own, step = np.arange(count), np.roll(ring, -1, axis=0) - ring
    owners, shares = [own, own], [np.zeros(count), np.ones(count)]
    for axis, lines in enumerate((x_edges, y_edges)):
        ends = np.stack([ring[:, axis], np.roll(ring[:, axis], -1)])
        first = np.searchsorted(lines, ends.min(axis=0), side='right')
        crossed = np.maximum(np.searchsorted(lines, ends.max(axis=0), side='left') - first, 0)
        owner = np.repeat(own, crossed)
        line = first[owner] + np.arange(owner.size) - np.repeat(np.cumsum(crossed) - crossed, crossed)
        owners.append(owner)
        shares.append(np.clip((lines[line] - ring[owner, axis]) / step[owner, axis], 0.0, 1.0))
    owner, share = np.concatenate(owners), np.concatenate(shares)
    order = np.lexsort((share, owner))
    owner, share = owner[order], share[order]
    piece = np.flatnonzero((owner[1:] == owner[:-1]) & (share[1:] > share[:-1]))
    edge, t0, t1 = owner[piece], share[piece], share[piece + 1]
    return edge, t0, t1, ring[edge] + 0.5 * (t0 + t1)[:, None] * step[edge]


def cell_shares(ring, x_edges, y_edges):
    """(nx, ny) exact share of each cell's area inside the closed simple polygon ring (n, 2) [m] (either direction)."""
    n_x, n_y = x_edges.size - 1, y_edges.size - 1
    edge, t0, t1, middle = _pieces(ring, x_edges, y_edges)
    rise = (t1 - t0) * (np.roll(ring[:, 1], -1) - ring[:, 1])[edge]
    i = np.searchsorted(x_edges, middle[:, 0], side='right') - 1
    j = np.searchsorted(y_edges, middle[:, 1], side='right') - 1
    # integral of x dy: a piece covers its own cell from its x to the cell's right side, and all cells right of it
    near = (j >= 0) & (j < n_y) & (i < n_x)
    whole = np.bincount((i[near] + 1) * n_y + j[near], rise[near], minlength=(n_x + 1) * n_y).reshape(n_x + 1, n_y)
    own = near & (i >= 0)
    partial = np.bincount(i[own] * n_y + j[own], (x_edges[i[own] + 1] - middle[own, 0]) * rise[own],
                          minlength=n_x * n_y).reshape(n_x, n_y)
    areas = -(partial + np.diff(x_edges)[:, None] * np.cumsum(whole, axis=0)[:n_x])
    shares = math.copysign(1.0, signed_area(ring)) * areas / np.outer(np.diff(x_edges), np.diff(y_edges))
    if shares.min() < -_SHARE_SLACK or shares.max() > 1.0 + _SHARE_SLACK:
        raise ValueError(f'shape outline: cell area shares {shares.min():g} .. {shares.max():g} leave [0, 1], so the '
                         'outline crosses itself')
    return np.clip(shares, 0.0, 1.0)


def vertex_gradient(ring, x_edges, y_edges, area_gradient):
    """dJ/d vertices (n, 2) of a dJ/d covered area (nx, ny) per cell of the grid (closed form, module header)."""
    edge, t0, t1, middle = _pieces(ring, x_edges, y_edges)
    padded = np.pad(area_gradient, 1)   # nothing is gained outside the grid
    on_piece = np.zeros(edge.size)
    slack_x, slack_y = (_ON_LINE * float(np.diff(lines).min()) for lines in (x_edges, y_edges))
    for sign in (-1.0, 1.0):   # the cells on both sides: one and the same unless the piece lies on a grid line
        on_piece += 0.5 * padded[np.searchsorted(x_edges, middle[:, 0] + sign * slack_x),
                                 np.searchsorted(y_edges, middle[:, 1] + sign * slack_y)]
    step = np.roll(ring, -1, axis=0) - ring
    normal = math.copysign(1.0, signed_area(ring)) * np.column_stack([step[:, 1], -step[:, 0]])   # length = the edge's
    end_weight = 0.5 * (t1 ** 2 - t0 ** 2)
    at_start = np.bincount(edge, on_piece * (t1 - t0 - end_weight), minlength=len(ring))
    at_end = np.bincount(edge, on_piece * end_weight, minlength=len(ring))
    return normal * at_start[:, None] + np.roll(normal * at_end[:, None], 1, axis=0)


# ---- outline ----
def _corner_shifts(ring, orientation):
    """Shift of each vertex per unit outward shift of every edge along its normal (mitred corners): (n1 + n2) / (1 + n1
    . n2) of the two edge normals. ring (..., n, 2), real or complex (complex-step derivative)."""
    step = np.roll(ring, -1, axis=-2) - ring
    length = np.sqrt(step[..., 0] ** 2 + step[..., 1] ** 2)
    normal = orientation * np.stack([step[..., 1], -step[..., 0]], axis=-1) / length[..., None]
    before = np.roll(normal, 1, axis=-2)
    return (before + normal) / (1.0 + np.sum(before * normal, axis=-1))[..., None]


def _crossing_problem(ring):
    """Why the closed ring is not a simple polygon ('' when it is): repeated vertices, an edge folded back on the one
    before, or two other edges that meet."""
    count = len(ring)
    if count < 3:
        return f'has {count} corners (3 are needed)'
    following = np.roll(ring, -1, axis=0)
    step = following - ring
    if not np.all(np.isfinite(ring)):
        return 'has corners that are not finite numbers'
    repeated = np.flatnonzero(np.all(step == 0.0, axis=1))
    if repeated.size:
        return f'repeats its corner {repeated[0] + 1} at ({ring[repeated[0], 0]:.6g}, {ring[repeated[0], 1]:.6g}) m'
    after = np.roll(step, -1, axis=0)
    folded = np.flatnonzero((step[:, 0] * after[:, 1] == step[:, 1] * after[:, 0]) & (np.sum(step * after, axis=1) < 0))
    if folded.size:
        x, y = following[folded[0]]
        return f'folds back on itself at ({x:.6g}, {y:.6g}) m'
    if count == 3:
        return ''
    first, second = np.triu_indices(count, 2)
    apart = (first != 0) | (second != count - 1)   # the last edge ends where the first one starts
    first, second = first[apart], second[apart]
    low, high = np.minimum(ring, following), np.maximum(ring, following)
    close = np.all((low[first] <= high[second]) & (low[second] <= high[first]), axis=1)
    first, second = first[close], second[close]

    def side(edge, points):
        offset = points - ring[edge]
        return np.sign(step[edge, 0] * offset[:, 1] - step[edge, 1] * offset[:, 0])

    meet = ((side(first, ring[second]) * side(first, following[second]) <= 0)
            & (side(second, ring[first]) * side(second, following[first]) <= 0))
    if not meet.any():
        return ''
    pair = [index[np.argmax(meet)] for index in (first, second)]
    places = ' and '.join(f'({ring[edge, 0]:.6g}, {ring[edge, 1]:.6g}) - ({following[edge, 0]:.6g}, '
                          f'{following[edge, 1]:.6g}) m' for edge in pair)
    return f'crosses or touches itself: edges {places}'


class ShapeOutline:
    """A closed polygon that follows named parameters: vertices(values) -> (corners (n, 2) [m], their derivatives (n, 2,
    m) by the m values), each value between its lower and upper bound. The number of corners is fixed."""

    def __init__(self, names, start, lower, upper, vertices):
        self.names = tuple(names)
        self.start, self.lower, self.upper = (np.array(item, dtype=np.float64) for item in (start, lower, upper))
        self._vertices = vertices
        if not self.names or any(item.shape != (len(self.names),) for item in (self.start, self.lower, self.upper)):
            raise ValueError('shape outline needs at least one parameter, each with a start, a lower and an upper '
                             'value')
        for name, start_value, low, high in zip(self.names, self.start, self.lower, self.upper):
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f"shape parameter '{name}': its lower bound {low:g} must be below its upper bound "
                                 f'{high:g}')
            if not low <= start_value <= high:
                raise ValueError(f"shape parameter '{name}' starts at {start_value:g}, outside its bounds {low:g} .. "
                                 f'{high:g}')

    def values(self, positions):
        """Parameter values of positions between the bounds (0 = lower, 1 = upper)."""
        return np.clip(self.lower + np.asarray(positions) * (self.upper - self.lower), self.lower, self.upper)

    @property
    def start_positions(self):
        return (self.start - self.lower) / (self.upper - self.lower)

    def ring(self, values, edge_offset=0.0):
        """(corners (n, 2), derivatives by the values (n, 2, m), derivatives by edge_offset (n, 2)) of the outline with
        every edge moved outward by edge_offset [m] (< 0: over-etched). ValueError naming the values when it is no
        simple polygon."""
        try:
            corners, slopes = self._vertices(values)
            self._require_simple(corners)
            orientation = math.copysign(1.0, signed_area(corners))
            shifts = _corner_shifts(corners, orientation)
            longest = float(np.sqrt(np.sum(shifts ** 2, axis=1)).max())
            if edge_offset == 0.0:
                return corners, slopes, shifts
            if longest > _MITRE_LIMIT:
                raise ValueError(f'has a corner sharper than {2.0 * math.degrees(math.asin(1.0 / _MITRE_LIMIT)):.0f} '
                                 'degrees: a uniform edge shift of such a tip is not defined; blunt it')
            steps = _COMPLEX_STEP * np.abs(corners - corners.mean(axis=0)).max() / np.maximum(
                np.abs(slopes).max(axis=(0, 1)), np.finfo(np.float64).tiny ** 0.5)
            moved = corners + 1j * np.moveaxis(slopes * steps, -1, 0)
            shift_slopes = np.moveaxis(_corner_shifts(moved, orientation).imag, 0, -1) / steps
            shifted = corners + edge_offset * shifts
            before, after = (np.roll(points, -1, axis=0) - points for points in (corners, shifted))
            if np.any(np.sum(before * after, axis=1) <= 0.0):
                raise ValueError(f'has an edge that an edge shift of {edge_offset:g} m removes: part of the shape is '
                                 'narrower than the shift allows')
            self._require_simple(shifted)
            return shifted, slopes + edge_offset * shift_slopes, shifts
        except ValueError as exc:
            settings = ', '.join(f'{name} = {value:.6g}' for name, value in zip(self.names, values))
            raise ValueError(f'the shape outline at {settings} {exc}') from exc

    @staticmethod
    def _require_simple(corners):
        problem = _crossing_problem(corners)
        if problem:
            raise ValueError(f'{problem}; tighten the bounds of the parameters')

    def check_bounds(self, edge_offsets=(0.0,)):
        """ValueError unless the outline is a simple polygon at the start, with all parameters at their lower / upper
        bounds and with each alone at its bounds (combinations in between are checked as the optimiser visits them)."""
        trials = [self.start, self.lower, self.upper]
        for index in range(len(self.names)):
            for bound in (self.lower, self.upper):
                trial = self.start.copy()
                trial[index] = bound[index]
                trials.append(trial)
        for trial in trials:
            for offset in edge_offsets:
                self.ring(trial, offset)


# ---- map ----
class ShapeMap:
    """Positions between the bounds of a ShapeOutline's parameters -> value per design cell, for the cells (cell_i,
    cell_j) of the grid x_edges, y_edges [m]; cells over one another (a 3D design; heights = their z widths) share their
    column's value. edge_offset [m] moves every edge outward (robust scenarios)."""

    layout = None             # no density image: the outline itself is the drawing (region.layout_result)
    projection_beta = 0.0     # a shape has neither filter nor projection; the study's stages scale 0
    projection_eta = 0.5

    def __init__(self, outline, cell_i, cell_j, x_edges, y_edges, eps_min, eps_max, heights=None):
        if not (math.isfinite(eps_min) and math.isfinite(eps_max)):
            raise ValueError(f'shape region values must be finite, got {eps_min!r}, {eps_max!r}')
        self.outline = outline
        self.eps_min, self.eps_max = float(eps_min), float(eps_max)
        self.edge_offset = 0.0
        self.n_cells, self.n_variables = int(cell_i.size), len(outline.names)
        box = [slice(int(index.min()), int(index.max()) + 1) for index in (cell_i, cell_j)]
        self.x_edges, self.y_edges = (np.asarray(edges, dtype=np.float64)[part.start:part.stop + 1]
                                      for edges, part in zip((x_edges, y_edges), box))
        self._cell_i, self._cell_j = cell_i - box[0].start, cell_j - box[1].start
        self._areas = np.outer(np.diff(self.x_edges), np.diff(self.y_edges))
        volumes = self._areas[self._cell_i, self._cell_j] * (1.0 if heights is None else heights)
        self._volume_shares = volumes / volumes.sum()
        self._solved = None   # (positions, edge offset, ring, its derivatives, corner shifts, shares per cell)
        outline.check_bounds()
        if not self.physical_density(outline.start_positions).any():
            low, high = outline.ring(outline.start)[0].min(axis=0), outline.ring(outline.start)[0].max(axis=0)
            raise ValueError(f'the shape outline ({low[0]:.4g}, {low[1]:.4g}) to ({high[0]:.4g}, {high[1]:.4g}) m '
                             f'covers no cell of its region ({self.x_edges[0]:.4g}, {self.y_edges[0]:.4g}) to '
                             f'({self.x_edges[-1]:.4g}, {self.y_edges[-1]:.4g}) m')

    def _solve(self, positions):
        """The outline and shares at `positions` and the present edge offset (the last ones kept)."""
        if (self._solved is None or self._solved[1] != self.edge_offset
                or not np.array_equal(self._solved[0], positions)):
            ring, slopes, shifts = self.outline.ring(self.outline.values(positions), self.edge_offset)
            shares = cell_shares(ring, self.x_edges, self.y_edges)[self._cell_i, self._cell_j]
            self._solved = (np.array(positions), self.edge_offset, ring, slopes, shifts, shares)
        return self._solved[2:]

    def physical_density(self, positions):
        """Share of each design cell's area inside the outline."""
        return self._solve(positions)[3].copy()

    def permittivity(self, positions):
        """eps_min + share (eps_max - eps_min) per design cell."""
        return self.eps_min + self._solve(positions)[3] * (self.eps_max - self.eps_min)

    def ring(self, positions):
        """Corners (n, 2) [m] of the outline."""
        return self._solve(positions)[0].copy()

    def _corner_gradient(self, positions, share_gradient):
        """dJ/d corners (n, 2) of a dJ/d share per design cell (summed over the cells of a column)."""
        ring = self._solve(positions)[0]
        columns = np.bincount(self._cell_i * self._areas.shape[1] + self._cell_j, share_gradient,
                              minlength=self._areas.size).reshape(self._areas.shape)
        return vertex_gradient(ring, self.x_edges, self.y_edges, columns / self._areas)

    def _position_gradient(self, positions, share_gradient):
        slopes = self._solve(positions)[1]
        return (np.tensordot(self._corner_gradient(positions, share_gradient), slopes, axes=2)
                * (self.outline.upper - self.outline.lower))

    def density_gradient(self, positions, eps_gradient):
        """dJ/d positions of a dJ/d value per design cell."""
        return self._position_gradient(positions, eps_gradient * (self.eps_max - self.eps_min))

    def edge_gradient(self, positions, eps_gradient) -> float:
        """dJ/d edge_offset [J per m]: the change of J when every edge moves outward (> 0: a wider shape gains)."""
        corners = self._corner_gradient(positions, eps_gradient * (self.eps_max - self.eps_min))
        return float(np.sum(corners * self._solve(positions)[2]))

    def eta_gradient(self, positions, eps_gradient) -> float:
        return float('nan')   # no projection threshold

    def fill_fraction(self, positions) -> float:
        """Share of the region's area (3D: volume) inside the outline."""
        return float(np.dot(self._volume_shares, self._solve(positions)[3]))

    def fill_gradient(self, positions):
        """d fill_fraction / d positions."""
        return self._position_gradient(positions, self._volume_shares)

    def value_codes(self) -> tuple:
        """((n_cells,) int64 code per cell, number of codes): the cells of one column share a code and a value."""
        _, codes = np.unique(self._cell_i * self._areas.shape[1] + self._cell_j, return_inverse=True)
        codes = codes.reshape(-1)
        return codes, int(codes.max()) + 1


# ---- regions ----
class _ShapeRegionMixin:
    """What a shape region does otherwise than the density region it extends: n_variables parameters, their history, the
    sensitivity to a uniform edge shift and the outline itself as the drawing."""

    has_outline = True

    def _use_outline(self, outline, widths=None):
        """Replace the density map built by the base constructor; widths = the cell widths [m] per axis of a 3D grid."""
        cells = [index + part.start for index, part in zip(np.nonzero(self.host_mask), self.box)]
        heights = None
        if widths is not None:
            height = ({0, 1, 2} - set(self.plane)).pop()
            heights = np.asarray(widths[height])[cells[height]]
        self.map = ShapeMap(outline, *(cells[axis] for axis in self.plane),
                            *(self._cell_edges[axis] for axis in self.plane), self.map.eps_min, self.map.eps_max,
                            heights=heights)
        self.density = outline.start_positions
        self.position_history = []               # positions between the bounds, one row per recorded iterate
        self.edge_sensitivity = float('nan')     # dJ/d edge offset of the last nominal evaluation
        # what the finished study adds to the result (model.shape_starts): a note, the arrays of several starts
        self.study_note, self.study_extras = '', {}

    def set_scenario(self, nominal_eta, sign, eta_shift, edge_shift):
        self.map.edge_offset = -sign * edge_shift   # sign 1: eroded, every edge inward

    def record_sensitivity(self, eps_gradient):
        self.edge_sensitivity = self.map.edge_gradient(self.density, eps_gradient)

    def record(self, iteration, objective):
        super().record(iteration, objective)
        self.position_history.append(self.density.copy())

    def layout_result(self) -> dict:
        """The layout entry of the result, which the fab export reads: outline (n, 2) [m], the grid box x_edges, y_edges
        [m] it was solved on and plane, the letters of the outline's two axes ('xy'; 'zx': first column z)."""
        return {'outline': self.map.ring(self.density), 'x_edges': self.map.x_edges, 'y_edges': self.map.y_edges,
                'extruded': len(self.box) == 3, 'plane': ''.join('xyz'[axis] for axis in self.plane)}


class ShapeRegion(_ShapeRegionMixin, DesignRegion):
    """DesignRegion of a 2D tensor mesh whose variables are the parameters of a ShapeOutline."""

    def __init__(self, domain, mask, array_names, outline, eps_min, eps_max, objective_unit='W/m'):
        super().__init__(domain, mask, array_names, eps_min, eps_max, objective_unit=objective_unit)
        self._use_outline(outline)


class ShapeRegion3D(_ShapeRegionMixin, TensorDesignRegion3D):
    """TensorDesignRegion3D whose cells over one another take the share of one ShapeOutline in `plane`, the grid axes of
    the outline's two columns ((0, 1): the xy plane; (2, 0): columns z, x, extruded along y)."""

    def __init__(self, domain, parts, array_names, outline, eps_min, eps_max, objective_unit='1', plane=(0, 1)):
        super().__init__(domain, parts, array_names, eps_min, eps_max, objective_unit=objective_unit, extruded=True,
                         plane=plane)
        self._use_outline(outline, widths=domain.cell_widths())


def shape_region_result(region) -> dict:
    """'xy' result of the recorded iterates versus iteration (0 = initial shape): series objective [region
    objective_unit] and, per parameter, '<name> position' (0 = lower, 1 = upper bound); extras variables (names),
    variable_start / _final / _lower / _upper (m,) and variable_history (iterates, m) in the parameters' own units,
    vertices (n, 2) [m] of the outline shown (columns: the two axes of layout['plane']), edge_sensitivity
    [objective_unit / m] and layout (layout_result). Without an iterate one point + note; else the
    region's study_note and study_extras."""
    outline = region.map.outline
    history = region.history or [(0, float('nan'), float('nan'))]
    positions = np.array(region.position_history if region.history else [region.density])
    layout = region.layout_result()
    series = {'objective': np.array([entry[1] for entry in history], dtype=np.float64)}
    series.update({f'{name} position': positions[:, index].copy() for index, name in enumerate(outline.names)})
    return {'kind': 'xy', 'x': np.array([entry[0] for entry in history], dtype=np.float64), 'x_label': 'Iteration',
            'x_unit': '1', 'y_label': 'Objective J', 'series': series,
            'series_units': {name: region.objective_unit if name == 'objective' else '1' for name in series},
            'n_cells': region.n_cells, 'n_variables': region.n_variables, 'eps_min': region.map.eps_min,
            'eps_max': region.map.eps_max, 'variables': list(outline.names), 'variable_start': outline.start,
            'variable_final': outline.values(region.density), 'variable_lower': outline.lower,
            'variable_upper': outline.upper, 'variable_history': outline.values(positions),
            'vertices': layout['outline'], 'edge_sensitivity': region.edge_sensitivity,
            'fill_fraction': region.map.fill_fraction(region.density), 'layout': layout,
            'note': (region.study_note if region.history
                     else 'no iteration recorded: only an optimization study records J'), **region.study_extras}
