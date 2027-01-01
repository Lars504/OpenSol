"""Minimum solid width and minimum gap of a planar density design (core.design_layout.DesignLayout): the differentiable
length-scale constraints an optimizer uses, the optimizer-independent measurement of a finished design and its
morphological clean-up. Host numpy, scipy.ndimage inside functions."""
# Constraint (geometric length-scale constraints: Zhou, Lazarov, Wang, Sigmund, Comput. Methods Appl. Mech. Eng. 293,
# 266, 2015). With rho_t = W rho (filtered) and rho_b (projected), a solid part at least as wide as the filter can carry
# has its ridge (grad rho_t = 0) above a threshold e, a void part its valley below a threshold d:
#   G_solid = sum_i a_i rho_b exp(-c |grad rho_t|^2) min(rho_t - e, 0)^2,
#   G_void  = sum_i a_i (1 - rho_b) exp(-c |grad rho_t|^2) min(d - rho_t, 0)^2   (a_i: cell areas).
# Thresholds: a straight strip of density 1 and width h filters to rho_t(x) = M(x + h/2) - M(x - h/2), M the cumulative
# line integral of the cone max(0, R - r); its nominal width w is where rho_t = eta. For the wanted w this fixes h and
# e = 2 M(h/2) (`erosion_threshold`; void: d = 1 - e at 1 - eta). w < 2 R is needed: at w = 2 R the ridge must reach 1.
# Decay: c = R^2 max((R / dx)^2, 12), so the indicator is still exp(-1) one cell off a ridge of curvature 2 / R^2 and
# < 1e-3 at an edge (slope ~ 1 / R). Normalisation: G / (DEFICIT^2 R dx) counts ridges of length R whose peak misses the
# threshold by DEFICIT, whatever the region's size; the constraint handed to the optimizer is its root minus 1 (<= 0:
# feasible), linear in the missing density, which a linearising optimizer needs.
#
# Measurement. The solid is rasterised (PIXELS_PER_CELL pixels per smallest cell, linear interpolation of the density,
# threshold) with its surroundings; the Euclidean distance transform gives twice the distance to the other phase as the
# local length at the medial pixels where two walls face each other: no neighbour lies clearly farther from the walls
# (off the medial line) and the distance does not grow along the medial line faster than sin(23 deg) per length. So a
# rounded or square corner (45 deg) is no width violation, a neck, a sliver, an island and a sharp tip are.
import math
from dataclasses import dataclass

import numpy as np

DEFICIT = 0.05              # missing peak density of one ridge of length R that the constraint tolerates
_DECAY_FLOOR = 12.0
_ROOT_FLOOR = 1e-12         # under the constraint's root: its slope stays finite at G = 0
_PROFILE_POINTS = 4001
PIXELS_PER_CELL = 3         # odd: on a uniform mesh the middle pixel sits on the cell centre
MAX_PIXELS = 2 ** 23        # larger rasters take larger pixels (the resolution reported grows with them)
_SEARCH_FACTOR = 3.0        # lengths are measured up to this multiple of the longest requested one
_NEAR_SLOPE = 0.35          # medial pixel: distance gain per pixel to the 8 neighbours at most this
_FACING_SLOPE = 0.4         # facing walls: gain per pixel at _FACING_REACH pixels (sin of half the angle between them)
_FACING_REACH = 5
_CLEANUP_ROUNDS = 20
_MAX_VIOLATIONS = 100       # listed (the count is complete)


# ---- constraint ----
def erosion_threshold(length, radius, eta=0.5, strips=False) -> float:
    """Filtered density e in (eta, 1] on the ridge of a straight strip whose nominal width (rho_t >= eta) is length [m]
    under the 2D conic filter of radius [m] (strips: the one that acts along their axis alone); ValueError when no ridge
    below 1 belongs to it (length >= 2 radius)."""
    length, radius, eta = float(length), float(radius), float(eta)
    if not (length > 0.0 and radius > 0.0 and 0.0 < eta < 1.0):
        raise ValueError(f'erosion threshold: length and radius must be > 0 and eta in (0, 1), got {length!r}, '
                         f'{radius!r}, {eta!r}')
    # line integral of the cone at offset s (units of R): sqrt(1 - s^2) - s^2 arcosh(1 / s)
    offset = np.linspace(0.0, 1.0, _PROFILE_POINTS)
    kernel = np.ones(_PROFILE_POINTS)
    if strips:
        kernel -= offset
    else:
        kernel[1:] = np.sqrt(1.0 - offset[1:] ** 2) - offset[1:] ** 2 * np.arccosh(1.0 / offset[1:])
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (kernel[1:] + kernel[:-1]))])
    integral *= 0.5 / integral[-1]

    def cumulative(position):
        return math.copysign(float(np.interp(abs(position), offset, integral)), position)

    half = 0.5 * length / radius
    low, high = 0.0, 2.0 + half   # half width of the density strip / R; its value at the nominal edge grows with it
    for _ in range(60):
        middle = 0.5 * (low + high)
        if cumulative(half + middle) - cumulative(half - middle) < eta:
            low = middle
        else:
            high = middle
    peak = 2.0 * cumulative(high)
    if peak > 1.0 - 1e-3:
        raise ValueError(f'a filter of radius {radius:g} m cannot hold a minimum length of {length:g} m: use a radius '
                         'above about half of it (as long as the length itself is a good choice)')
    return peak


class LengthScaleConstraint:
    """The solid and void length-scale constraints of one DesignLayout: minimum_width, minimum_gap [m] (0 = that one is
    off), eta the projection threshold of the nominal design."""

    def __init__(self, layout, minimum_width=0.0, minimum_gap=0.0, eta=0.5):
        self.layout = layout
        radius = layout.filter_radius
        if not (minimum_width > 0.0 or minimum_gap > 0.0):
            raise ValueError('length-scale constraint: give a minimum width or a minimum gap > 0')
        if not radius > 0.0:
            raise ValueError('a minimum width or gap needs a density filter (filter_radius > 0) on the design region')
        strips = layout.strip_axis is not None
        self.solid_threshold = erosion_threshold(minimum_width, radius, eta, strips) if minimum_width > 0.0 else None
        self.void_threshold = (1.0 - erosion_threshold(minimum_gap, radius, 1.0 - eta, strips) if minimum_gap > 0.0
                               else None)
        self.labels = (('minimum_width',) if minimum_width > 0.0 else ()) + (
            ('minimum_gap',) if minimum_gap > 0.0 else ())
        if strips:   # a ridge is a point of the axis: lengths in place of areas
            self._areas = layout.lateral_widths[0]
            spacing = float(self._areas.mean())
            self._scale = DEFICIT ** 2 * spacing
        else:
            self._areas = layout.areas
            spacing = math.sqrt(float(self._areas.mean()))
            self._scale = DEFICIT ** 2 * radius * spacing
        self._decay = radius ** 2 * max((radius / spacing) ** 2, _DECAY_FLOOR)
        self._stencils = self._gradient_stencils()

    def _gradient_stencils(self):
        """Per axis (lower cell, upper cell, 1 / distance) of the difference quotient of every layout cell: central,
        one-sided at the region's rim, 0 without neighbours."""
        layout = self.layout
        index = np.full((layout.shape[0] + 2, layout.shape[1] + 2), -1, dtype=np.int64)
        i, j = layout.cell_i + 1, layout.cell_j + 1
        own = np.arange(layout.n_cells)
        index[i, j] = own
        stencils = []
        for axis, (lower, upper) in enumerate(((index[i - 1, j], index[i + 1, j]), (index[i, j - 1], index[i, j + 1]))):
            lower, upper = np.where(lower >= 0, lower, own), np.where(upper >= 0, upper, own)
            position = layout.centres[axis][layout.cell_i if axis == 0 else layout.cell_j]
            distance = position[upper] - position[lower]
            stencils.append((lower, upper, np.divide(1.0, distance, out=np.zeros(layout.n_cells),
                                                     where=distance > 0.0)))
        return stencils

    def evaluate(self, design_map, density):
        """(values (m,), gradients (m, n) with respect to the densities) in the order of labels; design_map projects
        (DesignMap.projected at its present beta, eta). A value <= 0 is feasible."""
        layout = self.layout
        filtered = layout.filtered(density)
        projected, projected_slope = design_map.projected(filtered)
        slopes = [(filtered[upper] - filtered[lower]) * inverse for lower, upper, inverse in self._stencils]
        ridge = self._areas * np.exp(-self._decay * (slopes[0] ** 2 + slopes[1] ** 2))
        values, gradients = [], []
        for threshold, phase, phase_slope, sign in ((self.solid_threshold, projected, projected_slope, 1.0),
                                                    (self.void_threshold, 1.0 - projected, -projected_slope, -1.0)):
            if threshold is None:
                continue
            deficit = np.minimum(sign * (filtered - threshold), 0.0)
            terms = ridge * phase * deficit ** 2
            gradient = ridge * (phase_slope * deficit ** 2 + 2.0 * sign * phase * deficit)
            for (lower, upper, inverse), slope in zip(self._stencils, slopes):
                flow = -2.0 * self._decay * terms * slope * inverse
                gradient += (np.bincount(upper, flow, minlength=layout.n_cells)
                             - np.bincount(lower, flow, minlength=layout.n_cells))
            root = math.sqrt(float(terms.sum()) / self._scale + _ROOT_FLOOR)
            values.append(root - 1.0)
            gradients.append(layout.filter_transposed(gradient) / (2.0 * self._scale * root))
        return np.array(values), np.array(gradients)


# ---- measurement ----
@dataclass(eq=False)
class _Raster:
    """Pixel image of a design: solid and design (pixels of the region) bool (nx, ny), pixel centres x, y [m], the pixel
    size [m], the resolution of lengths read from it (the region's largest cell width) [m] and per axis the pixel each
    pixel repeats (itself, or its image behind a mirror plane; None without a mirror)."""
    solid: np.ndarray
    design: np.ndarray
    x: np.ndarray
    y: np.ndarray
    pixel: float
    resolution: float
    folds: tuple

    def mirrored(self, solid):
        """solid with the pixels behind the mirror planes set to their images."""
        for axis, fold in enumerate(self.folds):
            if fold is not None:
                solid = np.take(solid, fold, axis)
        return solid


def search_margin(minimum_width, minimum_gap) -> float:
    """Width [m] of the surroundings a measurement of these requested lengths looks at."""
    return 0.5 * _SEARCH_FACTOR * max(float(minimum_width), float(minimum_gap))


def measure_lengths(layout, values, threshold, minimum_width=0.0, minimum_gap=0.0, surroundings=None,
                    mirrors=None) -> dict:
    """Measured shortest solid width and gap [m] of the design values >= threshold (one value per layout cell): minimum_
    width, minimum_gap (inf: none shorter than 3 x the longest requested length), required_width, required_gap,
    resolution [m] (one cell: lengths are known within about it), passed (each requested length is reached within the
    resolution), n_violations and violations [[phase 'solid' | 'gap', x, y [m], length [m]], ...] (the shortest spot of
    each connected violation, shortest first, at most 100). surroundings (x_edges, y_edges, bool solid cells) [m]: the
    fixed structure around the region (None: the design's rim continued outward); mirrors ((x_lo, x_hi), (y_lo, y_hi))
    [m] (None: no plane there): planes behind which the drawing repeats mirrored, so half a gap drawn against a plane
    counts twice. Only spots inside the region count."""
    raster = _rasterized(layout, values, threshold, minimum_width, minimum_gap, surroundings, mirrors)
    return _measured(raster, minimum_width, minimum_gap)


def cleaned_design(layout, values, threshold, minimum_width=0.0, minimum_gap=0.0, surroundings=None, mirrors=None):
    """bool solid flag per layout cell of the thresholded design with the requested lengths enforced, aiming half a cell
    above them: solid opened by a disc of the width (thinner parts vanish), void opened by a disc of the gap (narrower
    gaps fill), then a disc drawn over every neck that is left, repeated until nothing is too short or after 20 rounds;
    the surroundings stay as they are. measure_lengths of the result tells whether it succeeded."""
    raster = _rasterized(layout, values, threshold, minimum_width, minimum_gap, surroundings, mirrors)
    solid, design = raster.solid, raster.design
    targets = [(length + 0.5 * raster.resolution) / raster.pixel if length > 0.0 else 0.0   # in pixels
               for length in (minimum_width, minimum_gap)]
    for _ in range(_CLEANUP_ROUNDS):
        for phase_is_solid, target in zip((True, False), targets):
            if target > 0.0:
                opened = _opened(solid == phase_is_solid, 0.5 * target)
                solid = raster.mirrored(np.where(design, opened == phase_is_solid, solid))
        repaired = False
        for phase_is_solid, target in zip((True, False), targets):
            if not target > 0.0:
                continue
            i, j, _ = _facing_walls(solid == phase_is_solid, design, target - 1.5)   # 1.5: pixel round-off
            if i.size:
                solid = raster.mirrored(np.where(design & _discs(solid.shape, i, j, 0.5 * target), phase_is_solid,
                                                 solid))
                repaired = True
        if not repaired:
            break
    x_centres, y_centres = layout.centres
    columns = np.abs(raster.x[None, :] - x_centres[:, None]).argmin(axis=1)
    rows = np.abs(raster.y[None, :] - y_centres[:, None]).argmin(axis=1)
    return solid[columns[layout.cell_i], rows[layout.cell_j]]


def _rasterized(layout, values, threshold, minimum_width, minimum_gap, surroundings, mirrors) -> _Raster:
    if not (minimum_width > 0.0 or minimum_gap > 0.0):
        raise ValueError('measuring a design needs a minimum width or a minimum gap > 0 to look for')
    smallest = float(min(widths.min() for axis, widths in enumerate(layout.widths)
                         if layout.strip_axis in (None, axis)))
    margin = search_margin(minimum_width, minimum_gap) + 2.0 * smallest
    spans = [(layout.x_edges[0], layout.x_edges[-1]), (layout.y_edges[0], layout.y_edges[-1])]
    if layout.strip_axis is None:
        area = math.prod(hi - lo + 2.0 * margin for lo, hi in spans)
        pixel = max(smallest / PIXELS_PER_CELL, math.sqrt(area / MAX_PIXELS))
    else:
        lo, hi = spans[layout.strip_axis]
        pixel = max(smallest / PIXELS_PER_CELL, (hi - lo + 2.0 * margin) / MAX_PIXELS)
    around = math.ceil(margin / pixel)
    axes = [lo + pixel * (np.arange(-around, math.ceil((hi - lo) / pixel - 1e-6) + around) + 0.5) for lo, hi in spans]
    if layout.strip_axis is not None:   # one row at mid height: a strip is as long as it needs to be
        axes[1 - layout.strip_axis] = np.array([0.5 * sum(spans[1 - layout.strip_axis])])
    image = layout.filled_image(np.asarray(values, dtype=np.float64))
    cells, inside = [], []
    for axis, (positions, edges, centres) in enumerate(zip(axes, (layout.x_edges, layout.y_edges), layout.centres)):
        cells.append(np.clip(np.searchsorted(edges, positions, side='right') - 1, 0, edges.size - 2))
        inside.append((positions > edges[0]) & (positions < edges[-1]))
        if centres.size > 1:   # linear between the centres, constant beyond the outermost ones
            lower = np.clip(np.searchsorted(centres, positions, side='right') - 1, 0, centres.size - 2)
            share = np.clip((positions - centres[lower]) / (centres[lower + 1] - centres[lower]), 0.0, 1.0)
            share = share[:, None] if axis == 0 else share[None, :]
            image = (np.take(image, lower, axis) * (1.0 - share) + np.take(image, lower + 1, axis) * share)
        else:
            image = np.take(image, np.zeros(positions.size, dtype=np.int64), axis)
    solid = image >= threshold
    design = layout.mask[np.ix_(*cells)] & inside[0][:, None] & inside[1][None, :]
    if surroundings is None:
        if not design.all():
            from scipy.ndimage import distance_transform_edt
            nearest = distance_transform_edt(~design, return_distances=False, return_indices=True)
            solid = solid[tuple(nearest)]
    else:
        *outer_edges, outer_solid = surroundings
        outer = [np.clip(np.searchsorted(edges, positions, side='right') - 1, 0, len(edges) - 2)
                 for edges, positions in zip(outer_edges, axes)]
        solid = np.where(design, solid, np.asarray(outer_solid, dtype=bool)[np.ix_(*outer)])
    largest = max(float(widths.max()) for widths in layout.lateral_widths)
    folds = []
    for axis, (positions, planes) in enumerate(zip(axes, mirrors or ((None, None), (None, None)))):
        low, high = planes if layout.strip_axis in (None, axis) else (None, None)
        folded = positions
        if low is not None:
            folded = np.where(folded < low, 2.0 * low - folded, folded)
        if high is not None:
            folded = np.where(folded > high, 2.0 * high - folded, folded)
        fold = np.clip(np.floor((folded - positions[0]) / pixel + 0.5).astype(np.int64), 0, positions.size - 1)
        folds.append(None if low is None and high is None else fold)
    raster = _Raster(solid, design, axes[0], axes[1], pixel, max(largest, PIXELS_PER_CELL * pixel), tuple(folds))
    raster.solid = raster.mirrored(solid)
    return raster


def _measured(raster, minimum_width, minimum_gap) -> dict:
    limit = _SEARCH_FACTOR * max(minimum_width, minimum_gap) / raster.pixel
    shortest, violations = {}, []
    for label, phase, required in (('solid', raster.solid, minimum_width), ('gap', ~raster.solid, minimum_gap)):
        i, j, length = _facing_walls(phase, raster.design, limit)
        shortest[label] = float(length.min()) * raster.pixel if length.size else math.inf
        short = length * raster.pixel < required - raster.resolution
        violations += _spots(raster, label, i[short], j[short], length[short])
    violations.sort(key=lambda entry: entry[3])
    return {'minimum_width': shortest['solid'], 'minimum_gap': shortest['gap'],
            'required_width': float(minimum_width), 'required_gap': float(minimum_gap),
            'resolution': raster.resolution, 'passed': not violations, 'n_violations': len(violations),
            'violations': violations[:_MAX_VIOLATIONS]}


def _spots(raster, label, i, j, length) -> list:
    """[label, x, y, length] [m] of the shortest pixel of every connected group of the pixels (i, j)."""
    if not i.size:
        return []
    from scipy.ndimage import binary_dilation
    from scipy.ndimage import label as connected
    image = np.zeros(raster.solid.shape, dtype=bool)
    image[i, j] = True
    # medial pixels of one narrow part may leave gaps of a pixel or two
    groups = connected(binary_dilation(image, np.ones((3, 3), dtype=bool), iterations=2),
                       structure=np.ones((3, 3)))[0][i, j]
    order = np.lexsort((length, groups))
    first = np.ones(order.size, dtype=bool)
    first[1:] = groups[order][1:] != groups[order][:-1]
    return [[label, float(raster.x[i[k]]), float(raster.y[j[k]]), float(length[k] * raster.pixel)]
            for k in order[first]]


def _facing_walls(phase, design, limit):
    """(i, j, length [pixels]) of the medial design pixels of phase between two facing walls (module header) less than
    limit pixels apart."""
    nothing = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)
    if phase.all() or not phase.any():
        return nothing
    from scipy.ndimage import distance_transform_edt
    distance = distance_transform_edt(phase)
    # the wall lies half a pixel before the nearest foreign centre; a strip of n pixels peaks at (n + 1) / 2 (odd) or
    # n / 2 (even): 2 d - 1/2 is n within half a pixel for both
    i, j = np.nonzero(phase & design & (2.0 * distance - 0.5 < limit))
    for reach, largest_slope in ((1, _NEAR_SLOPE), (_FACING_REACH, _FACING_SLOPE)):
        own, medial = distance[i, j], np.ones(i.size, dtype=bool)
        for step_i in range(-reach, reach + 1):
            for step_j in range(-reach, reach + 1):
                step = math.hypot(step_i, step_j)
                if not step or (reach > 1 and abs(step - reach) >= 0.5):   # the 8 neighbours, then a ring
                    continue
                other = distance[np.clip(i + step_i, 0, phase.shape[0] - 1), np.clip(j + step_j, 0, phase.shape[1] - 1)]
                medial &= other - own <= largest_slope * step
        i, j = i[medial], j[medial]
    return i, j, 2.0 * distance[i, j] - 0.5


def _opened(phase, radius):
    """Opening of phase by a disc of radius [pixels]: the union of the discs that fit into it (never larger than phase;
    beyond the image nothing is assumed, so a phase touching its rim continues outward)."""
    if phase.all() or not phase.any():
        return phase
    from scipy.ndimage import distance_transform_edt
    centres = distance_transform_edt(phase) >= radius
    if not centres.any():
        return centres
    return distance_transform_edt(~centres) < radius


def _discs(shape, i, j, radius):
    """bool image of the discs of radius [pixels] around the pixels (i, j)."""
    from scipy.ndimage import distance_transform_edt
    outside = np.ones(shape, dtype=bool)
    outside[i, j] = False
    return distance_transform_edt(outside) < radius
