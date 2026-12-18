"""Laplace single-layer boundary elements of conductors in a homogeneous dielectric (electrostatics_bem): flat
triangles (3D) or straight segments (planar 2D) carrying a constant charge density each, the lower triangle of the
symmetric Galerkin matrix (analytic inner integrals of near pairs, optional image panels of a grounded plane), its
Cholesky solve, and the potential / field sums of panel charges at points; host numpy (scipy.linalg inside
functions)."""
# Kernels K = 1 / r (3D) and K = ln r (2D), r = |x - y|, R = x - y. Per panel j the integrals I_j(x) = int_j K dS_y and
# F_j(x) = int_j R / r^d dS_y (3D: F = -grad_x I, 2D: F = +grad_x I) are analytic for every x off the panel's edges:
#   3D (Wilton et al. 1984; the van Oosterom-Strackee solid angle; the same formulas as acoustics.bem3d): with the
#     unit normal n of the corners' counter-clockwise order, w = (x - y_0).n, per edge e the outward in-plane normal
#     m_e, h_e = (a_e - x).m_e (> 0 inside), s-/s+ the edge ends along its tangent, R-/R+ their distances,
#     L_e = int_e dl / r = ln((R+ + s+) / (R- + s-)) (the cancellation-free form for s < 0), rho^2 = h^2 + w^2:
#     I = sum_e h_e L_e - |w| sum_e [atan(h s+ / (rho^2 + |w| R+)) - atan(h s- / (rho^2 + |w| R-))],
#     F = sum_e m_e L_e + n Omega, Omega = -2 atan2(a0.(a1 x a2), |a0||a1||a2| + ...) the solid angle signed like w;
#   2D: t the unit tangent, n = (-t_y, t_x), s-/s+ along t, h = (a - x).n, theta = atan(s+/h) - atan(s-/h)
#     = atan2(h (s+ - s-), h^2 + s+ s-) the angle the segment subtends:
#     I = [s ln r - s]_{s-}^{s+} + h theta,  F = -t ln(R+ / R-) - n theta.
# Galerkin entries I_ij = int_i int_j K dS_y dS_x by tiers of the centroid distance D over max(d_i, d_j) (d: the panel
# diameter): >= FAR_FACTOR the centroid rule a_i a_j K(D); >= NEAR_FACTOR the product rule ('middle' points on each
# side); >= TOUCH_FACTOR the 'near' rule on panel i x the analytic inner integral over panel j; closer (shared edges and
# corners) the composite 'touch' rule x analytic; the diagonal: 3D the finer composite 'self' rule x analytic (the inner
# integral is continuous on the panel, with log-type slopes at its edges), 2D exactly L^2 (ln L - 3/2). Only i >= j is
# assembled (scipy's Cholesky of the transposed, Fortran-ordered view reads exactly that triangle, in place: one n x n
# float64 array is the whole peak). Image panels (a grounded plane: K(x, y) - K(x, P y)) keep the matrix symmetric
# (|x - P y| = |P x - y|) and positive definite; their pairs take the same tiers (never self).
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

TOUCH_FACTOR = 1.5     # x max(d_i, d_j): pairs sharing an edge or a corner fall below this
NEAR_FACTOR = 3.0      # below: outer quadrature x analytic inner integral
FAR_FACTOR = 6.0       # below: product rule; beyond: centroid rule (relative error ~ (d / D)^2 / 24)
CHUNK_VALUES = 1_000_000    # (target, panel) pairs of one dense block (up to ten float64 arrays of it at once)
LISTED_VALUES = 200_000     # quadrature points per batch of listed (near) pairs (~50 float64 temporaries each)
# points per listed pair of each tier (3D, 2D): the estimates' pair costs
RULE_POINTS = {3: {'middle': 9, 'near': 6, 'touch': 96, 'self': 384}, 2: {'middle': 9, 'near': 8, 'touch': 32,
                                                                           'self': 0}}
_TINY = 1e-300
FOUR_PI = 4.0 * math.pi


@dataclass(frozen=True, eq=False)
class LaplacePanels:
    """Flat panels (host float64): corners (n, k, d) (3D: k = 3 triangle corners, d = 3; 2D: k = 2 segment ends,
    d = 2), centroids (n, d), measures (n,) (areas / lengths) and diameters (n,) (longest edge / length)."""
    corners: np.ndarray
    centroid: np.ndarray
    measure: np.ndarray
    diameter: np.ndarray

    @property
    def count(self) -> int:
        return int(self.measure.size)

    @property
    def dimensions(self) -> int:
        return int(self.corners.shape[2])

    def mirrored(self, axis, position) -> 'LaplacePanels':
        """The image panels in the plane (line) coordinate[axis] = position."""
        corners = self.corners.copy()
        corners[:, :, axis] = 2.0 * float(position) - corners[:, :, axis]
        centroid = self.centroid.copy()
        centroid[:, axis] = 2.0 * float(position) - centroid[:, axis]
        return LaplacePanels(corners, centroid, self.measure, self.diameter)


def laplace_panels(corners) -> LaplacePanels:
    """LaplacePanels of corners (n, 3, 3) (triangles) or (n, 2, 2) (segments); ValueError on a zero-measure panel."""
    corners = np.ascontiguousarray(corners, dtype=np.float64)
    if corners.ndim != 3 or corners.shape[1:] not in ((3, 3), (2, 2)):
        raise ValueError(f'panel corners must have shape (n, 3, 3) or (n, 2, 2), got {corners.shape}')
    if corners.shape[1] == 3:
        measure = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        diameter = np.linalg.norm(corners[:, (1, 2, 0)] - corners, axis=2).max(axis=1)
    else:
        measure = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
        diameter = measure.copy()
    if not np.all(measure > 0.0):
        raise ValueError(f'{int(np.sum(~(measure > 0.0))):,} panels have zero area / length')
    return LaplacePanels(corners, corners.mean(axis=1), measure, diameter)


# ---- quadrature rules: (barycentric weights of the corners (q, k), weights (q,) summing to 1) ----
@lru_cache(maxsize=None)
def _triangle_rule(degree, level) -> tuple:
    """Dunavant rule of `degree` on each of the 4^level sub-triangles of the barycentric lattice."""
    from .quadrature3d import triangle_face_rule
    bary, weights = triangle_face_rule(degree)
    m = 2 ** int(level)

    def corner(i, j):
        return (1.0 - (i + j) / m, i / m, j / m)

    subs = []
    for j in range(m):
        for i in range(m - j):
            subs.append((corner(i, j), corner(i + 1, j), corner(i, j + 1)))
            if i + j < m - 1:
                subs.append((corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)))
    points = np.concatenate([np.asarray(bary) @ np.asarray(sub) for sub in subs])
    total = np.tile(np.asarray(weights), len(subs)) / len(subs)
    points.flags.writeable = False
    total.flags.writeable = False
    return points, total


@lru_cache(maxsize=None)
def _segment_rule(points, pieces) -> tuple:
    """Gauss-Legendre rule of `points` on each of `pieces` equal parts of [0, 1] as (1 - t, t)."""
    nodes, weights = np.polynomial.legendre.leggauss(int(points))
    t = ((0.5 * (nodes + 1.0))[None, :] + np.arange(pieces)[:, None]) / pieces
    w = np.broadcast_to(0.5 * weights[None, :] / pieces, t.shape)
    t, w = t.ravel(), np.ascontiguousarray(w).ravel()
    bary = np.column_stack([1.0 - t, t])
    bary.flags.writeable = False
    w.flags.writeable = False
    return bary, w


_RULES = {3: {'middle': (_triangle_rule, (2, 0)), 'near': (_triangle_rule, (4, 0)), 'touch': (_triangle_rule, (4, 2)),
              'self': (_triangle_rule, (4, 3))},
          2: {'middle': (_segment_rule, (3, 1)), 'near': (_segment_rule, (8, 1)), 'touch': (_segment_rule, (8, 4))}}


def rule(dimensions, tier) -> tuple:
    """(barycentric (q, k), weights (q,)) of a quadrature tier ('middle', 'near', 'touch', 3D 'self')."""
    maker, arguments = _RULES[int(dimensions)][tier]
    return maker(*arguments)


def _points(bary, corners):
    """(k, q, d) points of barycentrics (q, c) on panels (k, c, d)."""
    return np.einsum('qc,kcd->kqd', bary, corners)


def _dot(a, b):
    return np.einsum('...d,...d->...', a, b)


def _cross(a, b):
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


# ---- analytic panel integrals (module header) ----
def triangle_integrals(x, corners, field=False) -> tuple:
    """(I (p,), F (p, 3) or None) of K = 1 / r over flat triangles corners (p, 3, 3) at points x (p, 3), paired."""
    c0, c1, c2 = corners[:, 0], corners[:, 1], corners[:, 2]
    normal = _cross(c1 - c0, c2 - c0)
    normal = normal / np.sqrt(_dot(normal, normal))[:, None]
    w = _dot(x - c0, normal)
    abs_w = np.abs(w)
    arms = [corners[:, edge] - x for edge in range(3)]
    lengths = [np.sqrt(_dot(arm, arm)) for arm in arms]
    single = np.zeros(x.shape[0])
    beta = np.zeros(x.shape[0])
    in_plane = np.zeros_like(x) if field else None
    for edge in range(3):
        a, b = arms[edge], arms[(edge + 1) % 3]
        side = b - a
        tangent = side / np.sqrt(_dot(side, side))[:, None]
        outward = _cross(tangent, normal)
        length_a, length_b = lengths[edge], lengths[(edge + 1) % 3]
        s_minus, s_plus = _dot(a, tangent), _dot(b, tangent)
        height = _dot(a, outward)
        rho2 = height * height + w * w
        forward = (s_plus + s_minus) > 0.0
        numerator = np.where(forward, length_b + s_plus, length_a - s_minus)
        denominator = np.where(forward, length_a + s_minus, length_b - s_plus)
        log_term = np.log(np.maximum(numerator, _TINY) / np.maximum(denominator, _TINY))
        single += height * log_term
        beta += (np.arctan2(height * s_plus, rho2 + abs_w * length_b)
                 - np.arctan2(height * s_minus, rho2 + abs_w * length_a))
        if field:
            in_plane += outward * log_term[:, None]
    single -= abs_w * beta
    if not field:
        return single, None
    a0, a1, a2 = arms
    triple = _dot(a0, _cross(a1, a2))
    denominator = (lengths[0] * lengths[1] * lengths[2] + _dot(a0, a1) * lengths[2] + _dot(a0, a2) * lengths[1]
                   + _dot(a1, a2) * lengths[0])
    omega = -2.0 * np.arctan2(triple, denominator)
    return single, in_plane + normal * omega[:, None]


def segment_integrals(x, ends, field=False) -> tuple:
    """(I (p,), F (p, 2) or None) of K = ln r over segments ends (p, 2, 2) at points x (p, 2), paired."""
    a = ends[:, 0] - x
    b = ends[:, 1] - x
    side = ends[:, 1] - ends[:, 0]
    tangent = side / np.sqrt(_dot(side, side))[:, None]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    s_minus, s_plus = _dot(a, tangent), _dot(b, tangent)
    height = _dot(a, normal)
    log_a = np.log(np.maximum(_dot(a, a), _TINY))     # ln r^2 at the ends (an end on x: its s is 0)
    log_b = np.log(np.maximum(_dot(b, b), _TINY))
    theta = np.arctan2(height * (s_plus - s_minus), height * height + s_plus * s_minus)
    single = 0.5 * (s_plus * log_b - s_minus * log_a) - (s_plus - s_minus) + height * theta
    if not field:
        return single, None
    return single, -tangent * (0.5 * (log_b - log_a))[:, None] - normal * theta[:, None]


def panel_integrals(x, corners, field=False) -> tuple:
    """triangle_integrals or segment_integrals by the panels' dimension."""
    return (triangle_integrals if corners.shape[2] == 3 else segment_integrals)(x, corners, field)


def _kernel(r2, dimensions):
    """K of squared distances: 1 / r (3D), ln r (2D)."""
    return 1.0 / np.sqrt(r2) if dimensions == 3 else 0.5 * np.log(r2)


def _batches(count, per_pair):
    step = max(1, LISTED_VALUES // max(int(per_pair), 1))
    for low in range(0, int(count), step):
        yield slice(low, min(int(count), low + step))


# ---- Galerkin pair integrals of listed (target, source) pairs ----
def _product_pairs(target, source, rows, columns, dimensions):
    """a_i a_j sum_ab w_a w_b K(x_a, y_b) on the 'middle' rule of both panels."""
    bary, weights = rule(dimensions, 'middle')
    pair_weights = np.outer(weights, weights)
    out = np.empty(rows.size)
    for part in _batches(rows.size, weights.size ** 2):
        x = _points(bary, target.corners[rows[part]])
        y = _points(bary, source.corners[columns[part]])
        delta = x[:, :, None, :] - y[:, None, :, :]
        values = _kernel(np.sum(delta * delta, axis=-1), dimensions)
        out[part] = np.einsum('kab,ab->k', values, pair_weights)
    return out * target.measure[rows] * source.measure[columns]


def _analytic_pairs(target, source, rows, columns, tier):
    """a_i sum_a w_a I_j(x_a) on rule `tier` of panel i (the inner integral analytic)."""
    dimensions = target.dimensions
    bary, weights = rule(dimensions, tier)
    q = weights.size
    out = np.empty(rows.size)
    for part in _batches(rows.size, q):
        x = _points(bary, target.corners[rows[part]]).reshape(-1, dimensions)
        inner, _ = panel_integrals(x, np.repeat(source.corners[columns[part]], q, axis=0))
        out[part] = inner.reshape(-1, q) @ weights
    return out * target.measure[rows]


def _self_integrals(panels, rows):
    """int_i int_i K of panels `rows`: 3D the 'self' rule x analytic, 2D exactly L^2 (ln L - 3/2)."""
    if panels.dimensions == 2:
        length = panels.measure[rows]
        return length * length * (np.log(length) - 1.5)
    return _analytic_pairs(panels, panels, rows, rows, 'self')


def _pair_block(target, source, low, high, own, out, scale, counts):
    """out (high - low, high) += scale x I(target rows low..high, source panels 0..high): far entries by the
    centroid rule, entries i >= j below FAR_FACTOR by their tier (module header)."""
    dimensions = target.dimensions
    centroid_t, centroid_s = target.centroid[low:high], source.centroid[:high]
    r2 = np.zeros(out.shape)
    for axis in range(dimensions):
        difference = centroid_t[:, axis, None] - centroid_s[None, :, axis]
        r2 += difference * difference
        del difference
    size = np.maximum(target.diameter[low:high, None], source.diameter[None, :high])
    ratio2 = r2 / (size * size)
    del size
    with np.errstate(divide='ignore', invalid='ignore'):
        values = _kernel(r2, dimensions)
    del r2
    values *= target.measure[low:high, None]
    values *= source.measure[None, :high]
    row_index = np.arange(low, high)
    listed = (ratio2 < FAR_FACTOR * FAR_FACTOR) & (np.arange(high)[None, :] <= row_index[:, None])
    local, columns = np.nonzero(listed)
    del listed
    tier_ratio = np.sqrt(ratio2[local, columns])
    del ratio2
    rows = local + low
    diagonal = (columns == rows) if own else np.zeros(rows.size, dtype=bool)
    groups = {'self': diagonal, 'touch': (tier_ratio < TOUCH_FACTOR) & ~diagonal,
              'near': (tier_ratio >= TOUCH_FACTOR) & (tier_ratio < NEAR_FACTOR), 'middle': tier_ratio >= NEAR_FACTOR}
    for tier, mask in groups.items():
        if not mask.any():
            continue
        pick_rows, pick_columns, pick_local = rows[mask], columns[mask], local[mask]
        if tier == 'self':
            corrected = _self_integrals(target, pick_rows)
        elif tier == 'middle':
            corrected = _product_pairs(target, source, pick_rows, pick_columns, dimensions)
        else:
            corrected = _analytic_pairs(target, source, pick_rows, pick_columns, tier)
        values[pick_local, pick_columns] = corrected
        counts[tier] = counts.get(tier, 0) + int(mask.sum())
    values *= scale
    out += values


def galerkin_lower(panels, *, scale, image=None, shift=0.0, counts=None) -> np.ndarray:
    """C-ordered float64 (n, n) whose lower triangle (i >= j) is A_ij = scale (I_ij - I'_ij) + shift a_i a_j (I' the
    image panels' integrals, none without `image`); the strict upper triangle holds unspecified values. counts (dict,
    updated): listed pairs per tier."""
    if image is not None and (image.count != panels.count or image.dimensions != panels.dimensions):
        raise ValueError('image panels must mirror the panels one to one')
    counts = {} if counts is None else counts
    n = panels.count
    matrix = np.empty((n, n), dtype=np.float64)
    rows_per_chunk = max(1, CHUNK_VALUES // max(n, 1))
    for low in range(0, n, rows_per_chunk):
        high = min(n, low + rows_per_chunk)
        out = matrix[low:high, :high]
        if shift:
            np.multiply(panels.measure[low:high, None], shift * panels.measure[None, :high], out=out)
        else:
            out[...] = 0.0
        _pair_block(panels, panels, low, high, True, out, float(scale), counts)
        if image is not None:
            _pair_block(panels, image, low, high, False, out, -float(scale), counts)
    return matrix


def cholesky_columns(matrix, rhs) -> np.ndarray:
    """matrix^-1 rhs of a symmetric positive definite matrix given by its lower triangle (galerkin_lower), factored in
    place (the matrix is destroyed); ValueError when it is not positive definite."""
    from scipy.linalg import LinAlgError, cho_factor, cho_solve
    try:
        factor = cho_factor(matrix.T, lower=False, overwrite_a=True, check_finite=False)
    except LinAlgError:
        raise ValueError('the single-layer matrix is not positive definite: overlapping or touching panels of '
                         'different conductors, or a conductor crossing the ground plane') from None
    solution = cho_solve(factor, np.asarray(rhs, dtype=np.float64), overwrite_b=False, check_finite=False)
    if not np.all(np.isfinite(solution)):
        raise ValueError('the single-layer solve gave non-finite charges')
    return solution


# ---- sums at points ----
def _point_block(panels, density, x, potential, field):
    """potential (p,) += sum_j density_j I_j(x), field (p, d) += sum_j density_j F_j(x): far panels by the centroid,
    the 'middle' rule below FAR_FACTOR diameters, analytic below NEAR_FACTOR."""
    dimensions = panels.dimensions
    delta = [x[:, axis, None] - panels.centroid[None, :, axis] for axis in range(dimensions)]
    r2 = sum(component * component for component in delta)
    with np.errstate(divide='ignore', invalid='ignore'):
        values = _kernel(r2, dimensions) * panels.measure[None, :]
        weight = panels.measure[None, :] / (r2 * np.sqrt(r2) if dimensions == 3 else r2)
    ratio2 = r2 / (panels.diameter * panels.diameter)[None, :]
    del r2
    rows, columns = np.nonzero(ratio2 < FAR_FACTOR * FAR_FACTOR)
    near = ratio2[rows, columns] < NEAR_FACTOR * NEAR_FACTOR
    del ratio2
    components = [component * weight for component in delta]
    del delta, weight
    if rows.size:
        exact = np.empty(rows.size)
        exact_field = np.empty((rows.size, dimensions))
        pick = np.flatnonzero(near)
        for part in _batches(pick.size, 1):
            index = pick[part]
            exact[index], exact_field[index] = panel_integrals(x[rows[index]], panels.corners[columns[index]], True)
        pick = np.flatnonzero(~near)
        bary, weights = rule(dimensions, 'middle')
        for part in _batches(pick.size, weights.size):
            index = pick[part]
            y = _points(bary, panels.corners[columns[index]])                  # (k, q, d)
            separation = x[rows[index], None, :] - y
            distance2 = np.sum(separation * separation, axis=-1)
            exact[index] = _kernel(distance2, dimensions) @ weights
            scale = weights[None, :] / (distance2 * np.sqrt(distance2) if dimensions == 3 else distance2)
            exact_field[index] = np.einsum('kqd,kq->kd', separation, scale)
        measure = panels.measure[columns]
        values[rows, columns] = exact * measure
        for axis in range(dimensions):
            components[axis][rows, columns] = exact_field[:, axis] * measure
    potential += values @ density
    for axis in range(dimensions):
        field[:, axis] += components[axis] @ density


def point_sums(panels, density, points, image=None) -> tuple:
    """(sum_j density_j (I_j - I'_j) (p,), sum_j density_j (F_j - F'_j) (p, d)) at points (p, d) off the panels (I',
    F' of the image panels; none without `image`)."""
    points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, panels.dimensions)
    density = np.asarray(density, dtype=np.float64).reshape(-1)
    potential = np.zeros(points.shape[0])
    field = np.zeros(points.shape)
    rows_per_chunk = max(1, CHUNK_VALUES // max(panels.count, 1))
    for low in range(0, points.shape[0], rows_per_chunk):
        part = slice(low, min(points.shape[0], low + rows_per_chunk))
        _point_block(panels, density, points[part], potential[part], field[part])
        if image is not None:
            _point_block(image, -density, points[part], potential[part], field[part])
    return potential, field


def log_capacity_radius(panels) -> float:
    """A length R0 > the logarithmic capacity of the panels' union (2 x the diagonal of their bounding box): the 2D
    kernel ln(R0 / r) is positive definite on any charge then (capacity <= diameter / 2)."""
    corners = panels.corners.reshape(-1, panels.dimensions)
    return 2.0 * float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0)))

