"""Force and moment between two sets of charged fem.bem_laplace panels (a body and everything outside it, images in
planes included) by the interaction integral of their charges: the self part of a rigid body is left out instead of
summed to its exact 0, so no square of an edge-singular density appears. Host numpy (scipy's cKDTree lists the near
pairs); used by the force_calculation of electrostatics_bem."""
# F = int_body sigma(x) E(x) dS, E the field of the charges OUTSIDE the body (interaction, unit kernel: sum over the
# pairs of sigma_i sigma_j int_i int_j R / r^d dS_y dS_x, x 1 / (4 pi eps) in 3D and on rings, 1 / (2 pi eps) in planar
# 2D), M = int r x sigma E dS about the origin. A pair and its exchange give opposite forces up to the quadrature.
# Quadrature, by the tiers of bem_laplace (centroid distance D over max(d_i, d_j)), as its Galerkin entries:
#   every pair: the centroid rule on the body panel x the field sums of the outside panels (point_sums: analytic near a
#     panel; or point_sums_hmatrix for many pairs);
#   listed pairs D < FAR_FACTOR max(d): that value replaced by the outer rule of the pair's tier ('middle', 'near',
#     'touch') x the 'middle' rule or the analytic field of the outside panel. All touching neighbours of a body panel
#     share one outer rule, so the jumps of the single panels' fields across a narrow gap cancel in their sum.
# Images: outside_panels adds the image sets as further panels. The images of the body itself in the planes it is joined
# to (a body cut by a mirror plane) are the body: left out; those in other planes (a grounded plane it stands above, a
# mirror plane it does not reach) are other bodies.
import itertools

import numpy as np

from .bem_hmatrix import point_sums_hmatrix
from .bem_laplace import (CHUNK_VALUES, FAR_FACTOR, NEAR_FACTOR, TOUCH_FACTOR, LaplacePanels, _batches, _inner_points,
                          _listed_point_values, _point_pair_integrals, _points, _radial_weights, point_sums, rule)

NEAR_PAIRS = 500_000   # candidate near pairs listed at once (a larger group of body panels is halved)


def select_panels(panels, rows) -> LaplacePanels:
    """The LaplacePanels `rows` (bool or int) of panels."""
    return LaplacePanels(panels.corners[rows], panels.centroid[rows], panels.measure[rows], panels.diameter[rows],
                         panels.axisymmetric)


def outside_panels(panels, density, own, planes=(), joined=()) -> tuple:
    """(LaplacePanels, density) of every charge outside a body: the drawn panels but `own` (bool per panel) and the
    images of all panels in every product of the reflections in planes ((axis, position, sign), ...), without the own
    panels' images in products of `joined` planes only (indices into planes: the planes the body is cut by). Count 0
    when nothing is outside."""
    own = np.asarray(own, dtype=bool)
    joined = frozenset(joined)
    others = np.flatnonzero(~own)
    everything = np.arange(panels.count)
    parts, densities = [select_panels(panels, others)], [density[others]]
    for count in range(1, len(planes) + 1):
        for subset in itertools.combinations(range(len(planes)), count):
            rows = others if joined.issuperset(subset) else everything
            image, sign = select_panels(panels, rows), 1.0
            for index in subset:
                axis, position, parity = planes[index]
                image, sign = image.mirrored(axis, position), sign * float(parity)
            parts.append(image)
            densities.append(sign * density[rows])
    return (LaplacePanels(*(np.concatenate([getattr(part, name) for part in parts])
                            for name in ('corners', 'centroid', 'measure', 'diameter')), panels.axisymmetric),
            np.concatenate(densities))


def closest_panels(body, outside) -> tuple:
    """(centroid distance, larger diameter) [m] of the nearest-neighbour pair (body panel, outside panel) with the
    smallest ratio of the two; a ratio below 1 means a gap narrower than a panel. (inf, 0) with nothing outside."""
    if not outside.count:
        return np.inf, 0.0
    from scipy.spatial import cKDTree
    distance, nearest = cKDTree(outside.centroid).query(body.centroid)
    size = np.maximum(body.diameter, outside.diameter[nearest])
    row = int(np.argmin(distance / size))
    return float(distance[row]), float(size[row])


class _Totals:
    """Sums of point forces (k, d) at points (k, d): force (d,), moment (3,) about the origin (planar: z only)."""

    def __init__(self, dimensions):
        self.force = np.zeros(dimensions)
        self.moment = np.zeros(3)

    def add(self, points, forces) -> None:
        self.force += forces.sum(axis=0)
        if points.shape[1] == 3:
            self.moment += np.cross(points, forces).sum(axis=0)
        else:
            self.moment[2] += float(np.sum(points[:, 0] * forces[:, 1] - points[:, 1] * forces[:, 0]))


def interaction(body, body_density, outside, outside_density, *, tolerance=None) -> tuple:
    """(force (d,), moment (3,) about the origin) of the body panels in the unit-kernel field of the outside panels
    (module comment; the caller scales by 1 / (4 pi eps) or 1 / (2 pi eps)). tolerance: the field sums through
    fem.bem_hmatrix.point_sums_hmatrix to this relative tolerance (None: direct sums). Ring panels: forces of whole
    rings, only the axial component [1] is a total (the moment is meaningless). Panels of the two sets may not
    overlap."""
    if body.axisymmetric != outside.axisymmetric or body.dimensions != outside.dimensions:
        raise ValueError('interaction: both panel sets must be of one kind')
    totals = _Totals(body.dimensions)
    if not outside.count or not body.count:
        return totals.force, totals.moment
    charge = body.measure * np.asarray(body_density, dtype=np.float64)
    outside_density = np.asarray(outside_density, dtype=np.float64)
    if tolerance is None:
        _, field = point_sums(outside, outside_density, body.centroid)
    else:
        _, field = point_sums_hmatrix(outside, outside_density, body.centroid, tolerance=tolerance)
    totals.add(body.centroid, charge[:, None] * field)
    for rows, columns, ratio in _near_pairs(body, outside):
        _replace_near(totals, body, charge, outside, outside_density, rows, columns, ratio)
    if not (np.all(np.isfinite(totals.force)) and np.all(np.isfinite(totals.moment))):
        raise ValueError('non-finite force between the panels (overlapping bodies?)')
    return totals.force, totals.moment


def _replace_near(totals, body, charge, outside, density, rows, columns, ratio) -> None:
    """Add to totals, for listed pairs, the tiered double integral minus the centroid value point_sums gave them."""
    dimensions = body.dimensions
    tiers = {'touch': ratio < TOUCH_FACTOR, 'near': (ratio >= TOUCH_FACTOR) & (ratio < NEAR_FACTOR),
             'middle': ratio >= NEAR_FACTOR}
    for tier, mask in tiers.items():
        pick = np.flatnonzero(mask)
        if not pick.size:
            continue
        bary, weights = rule(dimensions, tier)
        q = weights.size
        for part in _batches(pick.size, q * _inner_points(outside)):
            i, j = rows[pick[part]], columns[pick[part]]
            points = _points(bary, body.corners[i])                                        # (m, q, d)
            quadrature = _radial_weights(body, i, points, weights) * (charge[i] * density[j])[:, None]
            flat = points.reshape(-1, dimensions)
            _, field = _point_pair_integrals(outside, flat, np.arange(flat.shape[0]), np.repeat(j, q),
                                             np.full(flat.shape[0], tier != 'middle'))
            totals.add(flat, field * quadrature.reshape(-1, 1))
    for low in range(0, rows.size, CHUNK_VALUES):
        i, j = rows[low:low + CHUNK_VALUES], columns[low:low + CHUNK_VALUES]
        _, field = _listed_point_values(outside, body.centroid, i, j)
        totals.add(body.centroid[i], -(charge[i] * density[j])[:, None] * field)


def _size_classes(panels) -> list:
    """[panel rows] of panels within a factor 2 in diameter."""
    level = np.floor(np.log2(panels.diameter)).astype(np.int64)
    return [np.flatnonzero(level == value) for value in np.unique(level)]


def _near_pairs(body, outside):
    """Yield (body rows, outside rows, D / max(d_i, d_j)) of the pairs with a ratio below FAR_FACTOR. One k-d tree
    search per pair of size classes, so a few large panels do not widen the search among small ones."""
    from scipy.spatial import cKDTree
    sources = [(rows, cKDTree(outside.centroid[rows]), float(outside.diameter[rows].max()))
               for rows in _size_classes(outside)]
    for target_rows in _size_classes(body):
        target_size = float(body.diameter[target_rows].max())
        for source_rows, tree, source_size in sources:
            radius = FAR_FACTOR * max(target_size, source_size)
            groups = [target_rows]
            while groups:
                group = groups.pop()
                targets = cKDTree(body.centroid[group])
                count = int(targets.count_neighbors(tree, radius))
                if not count:
                    continue
                if count > NEAR_PAIRS and group.size > 1:
                    groups += [group[:group.size // 2], group[group.size // 2:]]
                    continue
                pairs = targets.sparse_distance_matrix(tree, radius, output_type='ndarray')
                rows, columns = group[pairs['i']], source_rows[pairs['j']]
                ratio = pairs['v'] / np.maximum(body.diameter[rows], outside.diameter[columns])
                keep = ratio < FAR_FACTOR
                if keep.any():
                    yield rows[keep], columns[keep], ratio[keep]
