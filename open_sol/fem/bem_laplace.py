"""Laplace boundary elements on flat panels (triangles in 3D, straight segments in planar 2D, straight meridional
segments of axisymmetric (r, z) ring panels): the single-layer Galerkin matrix of constant panel densities (the lower
triangle for electrostatics_bem's dense conductors, full row blocks, or listed entries for fem.bem_hmatrix; analytic
inner integrals of near pairs, optional image panels of a grounded plane), its Cholesky solve, the potential / field
sums of panel charges at points, and for P1 traces (the FEM-BEM exterior of fem.bem_coupling; on rings also the
azimuthal vector potential A_phi of ring currents) the double layer of linear densities, the surface curls and the trace
mass; host numpy (scipy inside functions)."""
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
# float64 array is the whole peak). Image panels (`image`: signed_images; a grounded plane: K(x, y) - K(x, P y),
# a mirror plane + K(x, P y), several planes on different axes every product of their reflections with the product of
# the signs: plane_images) keep the matrix symmetric (|x - P y| = |P x - y|) and positive definite on panels that lie
# on one side of every plane; their pairs take the same tiers (never self). galerkin_entries gives
# any listed (target, source) pairs by the same tiers (_tier_values, shared with the dense blocks), so an H-matrix's
# near blocks equal the dense entries and its ACA rows / columns are the dense matrix's rows / columns.
# Axisymmetric ring panels (LaplacePanels.axisymmetric; corners (n, 2, 2) in the meridional half-plane, (r, z) with
# r >= 0, each segment standing for its surface of revolution about the z axis): measure = the ring area 2 pi r_c L,
# diameter = L (tiers, admissibility: meridional distances). The kernel is the 3D 1 / r averaged over the source ring:
#   f(x, y') = (1 / 2 pi) int_0^2pi dphi / |x - y(phi)| = 2 K(m) / (pi R+),  R+^2 = (r + r')^2 + (z - z')^2,
#   R-^2 = (r - r')^2 + (z - z')^2, m = 4 r r' / R+^2, 1 - m = R-^2 / R+^2 (K, E complete elliptic integrals of
#   parameter m, scipy.special.ellipkm1(1 - m) / ellipe(m));
# a unit ring charge q at (r', z') has the potential q f / (4 pi eps) and a surface density sigma on a ring panel
# carries q = sigma 2 pi r' ds', so I_j(x) = int_j 2 pi r' f ds' is the 3D panel integral of 1 / r over the ring
# surface (the scale 1 / (4 pi eps) of 3D) and the Galerkin entry I_ij = int_i 2 pi r ds int_j 2 pi r' f ds' (test
# measure 2 pi r ds). F = -grad_x f (components r, z; D = (E - (1 - m) K) / m, its series pi / 4 (1 + m / 8 + 3 m^2 /
# 64) for m <= RING_SERIES_M; no 1 / r anywhere, so points and panels on the axis need no case: K(0) = E(0) = pi / 2):
#   F_r = (2 / pi) [K (r + r') - 2 r' D (r'^2 - r^2 + dz^2) / R-^2] / R+^3,  F_z = (2 / pi) dz E / (R+ R-^2).
# Far tiers as above with f in place of K (the product rule weighs each point by its 2 pi r); the analytic tiers by
# singularity subtraction (ring_integrals): K(m) ~ ln(4 / sqrt(1 - m)) makes 2 pi r' f = -2 ln rho + (a remainder
# continuous like rho ln rho), rho = R- the meridional distance, so I_j = int_j (2 pi r' f + 2 ln rho) by the 'ring'
# Gauss rule - 2 x the 2D segment integral of ln rho (segment_integrals), F_j likewise with 2 x the 2D segment field;
# the diagonal by the 'self' outer rule x ring_integrals (the 'ring' inner rule never meets the outer points). Image
# panels mirror z only (an r mirror is no surface of revolution). The field's remainder keeps the curvature term's
# log singularity (~ ln rho / r along e_r), integrated by the 'ring' rule as it is (near points, the DL self pair).
# The FEM-BEM exterior on rings (fem.bem_coupling, axisymmetric potentials) needs two more ring kernels:
#   the cosine moment f1(x, y') = (1 / 2 pi) int cos(phi) dphi / |x - y(phi)| = (2 / (pi R+)) ((2 - m) K - 2 E) / m
#     (series (m / (8 R+)) (1 + 3 m / 4 + 75 m^2 / 128) for m <= RING_SERIES_M; f1 - f has no singularity, so
#     ring_integrals(cosine=True) subtracts the same -2 ln rho): Maue's hypersingular kernel, since on a surface of
#     revolution the surface curl of an axisymmetric trace is (du/ds) e_phi (n x t = e_phi for the left normal n of
#     the meridional tangent t) and e_phi(phi_x) . e_phi(phi_y) = cos(phi_x - phi_y), so
#     <W u, v> = (1 / 4 pi) int_i 2 pi r ds int_j 2 pi r' f1 ds' (du/ds)_j (dv/ds)_i: the single-layer Galerkin
#     machinery with f1 in place of f (galerkin_rows(cosine=True)) between the 2D surface curls (d/ds per panel);
#   the double layer of a linear density, by symmetry of f: int_i dS_x int_j lambda_c d/dn_y (1 / |x - y|) dS_y =
#     int_j lambda_c(y) n_j . grad_y I_i(y) dS_y = -int_j lambda_c n_j . F_i(y) 2 pi r ds: the outer rule on the
#     SOURCE panel j and ring_integrals of the TARGET panel i at its points (on the own panel the principal value
#     drops the normal part of the subtracted 2D field, -n theta: on_panel); far pairs the centroid rule
#     measure_i (int_j lambda_c dS) df/dn_y (ring_kernel with the points swapped: f is symmetric).
# The same exterior for the azimuthal vector potential A_phi of coaxial ring currents ('vector_potential';
# (Laplacian - 1 / r^2) A_phi = 0, the azimuthal mode 1 of 1 / |x - y|), in the pair (A_phi, B_t) that is continuous
# across a surface without a sheet current, B_t = (1 / r) d(r A_phi)/dn = n_r B_z - n_z B_r (n the panel normal):
#   single layer: a unit surface current on a ring panel has the potential f1 (mu0 / (4 pi) f1 x 2 pi r' is the mutual
#     inductance of two coaxial rings per 2 pi r), so V is the Galerkin pass with f1 (cosine=True);
#   double layer: k(x, y) = (1 / r') d(r' f1)/dn_y, the tangential field of the target ring at the source point:
#     ring_kernel(cosine=True, field=True) returns F = -(1 / r) grad_x (r f1); with D as above and Q = D - E / 2 (series
#     (pi / 4) m (3 / 8 + 3 m / 32 + 45 m^2 / 1024) for m <= RING_SERIES_M; no 1 / r, no cancellation at the axis)
#       F_r = -(2 / pi) (r' E - 2 r Q) / (R+ R-^2),  F_z = (4 / pi) dz Q / (R+ R-^2).
#     2 pi r' F = 2 (x - y) / rho^2 + e_r ln rho / r + bounded: ring_integrals subtracts the second logarithm too where
#     the point lies at least a panel length off the axis (nearer to it 1 / r is no constant over the panel);
#   hypersingular: <W u, v> = (1 / 4 pi) int int f B_n(u) B_n(v) dS dS with the surface flux density B_n(u) = (1 / r)
#     d(r u)/ds of the trace (s along the corner order, n its left normal: B_n = n . curl(u e_phi)), so its kernel is
#     the plain mean f (cosine=False): a potential jump u is a layer of magnetic charge B_n(u).
# The trace on a panel is the one whose flux function psi = r A_phi is linear in the swept area a(s) = int_0^s r ds /
# (r_c L): B_n is then constant per panel (surface_curls: the flux 2 pi (psi_1 - psi_0) through it / its area), the
# corner functions are r_0 (1 - a) / r and r_1 a / r (_potential_shapes), exact for A_phi = r and 1 / r on a panel z =
# const, linear on one r = const (O(h^2) from the FEM's trace between, equal at the corners), and a corner on the axis
# (A_phi = 0 there) drops out by itself. f1 and F_z vanish like r at the axis, which the centroid rule misses however
# far the pair is: the far entries take the panels' second radial moments (_axis_factors, corner_moments).
import itertools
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
RING_INNER_POINTS = 35      # points of the 'ring' rule (7-point Gauss on 5 pieces): kernel values per inner integral
# ring kernel evaluations (complete elliptic integrals) per listed ring pair of each tier: the estimates' pair costs
RING_RULE_POINTS = {'middle': 9, 'near': 8 * RING_INNER_POINTS, 'touch': 32 * RING_INNER_POINTS,
                    'self': 32 * RING_INNER_POINTS}
RING_SERIES_M = 1e-3        # parameter m at or below which D = (E - (1 - m) K) / m takes its series (cancellation)
_TINY = 1e-300
FOUR_PI = 4.0 * math.pi


@dataclass(frozen=True, eq=False)
class LaplacePanels:
    """Flat panels (host float64): corners (n, k, d) (3D: k = 3 triangle corners, d = 3; 2D: k = 2 segment ends,
    d = 2), centroids (n, d), measures (n,) (areas / lengths) and diameters (n,) (longest edge / length).
    axisymmetric: ring panels (module header): corners (n, 2, 2) the meridional (r, z) segments, measures the ring
    areas 2 pi r_c L, diameters the lengths L; `dimensions` stays 2 (the meridional coordinates)."""
    corners: np.ndarray
    centroid: np.ndarray
    measure: np.ndarray
    diameter: np.ndarray
    axisymmetric: bool = False

    @property
    def count(self) -> int:
        return int(self.measure.size)

    @property
    def dimensions(self) -> int:
        return int(self.corners.shape[2])

    def mirrored(self, axis, position) -> 'LaplacePanels':
        """The image panels in the plane (line) coordinate[axis] = position (ring panels: z = position only)."""
        if self.axisymmetric and int(axis) != 1:
            raise ValueError('axisymmetric ring panels mirror in a plane z = const only (axis 1)')
        corners = self.corners.copy()
        corners[:, :, axis] = 2.0 * float(position) - corners[:, :, axis]
        centroid = self.centroid.copy()
        centroid[:, axis] = 2.0 * float(position) - centroid[:, axis]
        return LaplacePanels(corners, centroid, self.measure, self.diameter, self.axisymmetric)


def plane_images(panels, planes) -> tuple:
    """((image LaplacePanels, sign), ...) of every product of the reflections in planes ((axis, position, sign), ...),
    at most one per axis (else infinitely many images: ValueError): sign +1 a mirror plane (even charge), -1 a grounded
    or odd plane, products multiply. The panels must lie on one side of every plane, none in it."""
    axes = [int(axis) for axis, _, _ in planes]
    if len(set(axes)) != len(axes):
        raise ValueError('two parallel image planes would need infinitely many images: keep one plane per axis')
    images = []
    for count in range(1, len(planes) + 1):
        for subset in itertools.combinations(planes, count):
            image, total = panels, 1.0
            for axis, position, sign in subset:
                image, total = image.mirrored(axis, position), total * float(sign)
            images.append((image, total))
    return tuple(images)


def signed_images(panels, image) -> tuple:
    """((LaplacePanels, sign), ...) of an `image` argument of this module and fem.bem_hmatrix: None (no images), the
    LaplacePanels of one grounded plane (sign -1) or such a sequence (plane_images); ValueError unless every image
    mirrors the panels one to one."""
    if image is None:
        return ()
    images = ((image, -1.0),) if isinstance(image, LaplacePanels) else tuple(image)
    for mirrored, _ in images:
        if (mirrored.count != panels.count or mirrored.dimensions != panels.dimensions
                or mirrored.axisymmetric != panels.axisymmetric):
            raise ValueError('image panels must mirror the panels one to one')
    return images


AXIS_TOLERANCE = 1e-12      # x the largest |corner coordinate|: ring panel corners this far below r = 0 sit on the axis


def laplace_panels(corners, axisymmetric=False) -> LaplacePanels:
    """LaplacePanels of corners (n, 3, 3) (triangles) or (n, 2, 2) (segments; axisymmetric: (r, z) ring panels, r >= 0,
    corners within AXIS_TOLERANCE below r = 0 put on the axis); ValueError on a zero-measure panel (a ring panel: zero
    length or lying on the axis) or a ring panel corner at r < 0."""
    corners = np.ascontiguousarray(corners, dtype=np.float64)
    if corners.ndim != 3 or corners.shape[1:] not in ((3, 3), (2, 2)):
        raise ValueError(f'panel corners must have shape (n, 3, 3) or (n, 2, 2), got {corners.shape}')
    if axisymmetric:
        if corners.shape[1:] != (2, 2):
            raise ValueError(f'axisymmetric ring panels need (r, z) segment corners (n, 2, 2), got {corners.shape}')
        radius = corners[:, :, 0]
        scale = float(np.max(np.abs(corners))) if corners.size else 0.0
        if np.any(radius < -AXIS_TOLERANCE * scale):
            below = int(np.sum(np.any(radius < -AXIS_TOLERANCE * scale, axis=1)))
            raise ValueError(f'{below:,} ring panels reach r < 0 (the axis is r = 0: draw the meridional half-plane '
                             'x = r >= 0)')
        if np.any(radius < 0.0):
            corners = corners.copy()
            corners[:, :, 0] = np.maximum(radius, 0.0)
        length = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
        measure = 2.0 * math.pi * corners[:, :, 0].mean(axis=1) * length
        if not np.all(measure > 0.0):
            raise ValueError(f'{int(np.sum(~(measure > 0.0))):,} ring panels have zero area (zero length, or lying on '
                             'the axis r = 0)')
        return LaplacePanels(corners, corners.mean(axis=1), measure, length, True)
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
          2: {'middle': (_segment_rule, (3, 1)), 'near': (_segment_rule, (8, 1)), 'touch': (_segment_rule, (8, 4)),
              # ring panels only (planar 2D diagonals are closed forms): the diagonal's outer rule and the inner rule
              # of ring_integrals (RING_INNER_POINTS; its points differ from every outer rule's)
              'self': (_segment_rule, (8, 4)), 'ring': (_segment_rule, (7, 5))}}


def rule(dimensions, tier) -> tuple:
    """(barycentric (q, k), weights (q,)) of a quadrature tier ('middle', 'near', 'touch', 'self'; 2D 'ring')."""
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


def ring_kernel(x_r, x_z, y_r, y_z, field=False, cosine=False) -> tuple:
    """(f, F_r, F_z) of points (x_r, x_z) and rings of radius y_r at height y_z (arrays, broadcast): the mean inverse
    distance f = 2 K(m) / (pi R+) and F = -grad_x f (module header; F_r, F_z None unless field); cosine: the cos(phi)
    moment f1 instead of f and F = -(1 / x_r) grad_x (x_r f1), the curl form of the vector potential A_phi (header).
    Coincident points give inf / nan (callers list such pairs in their analytic tiers)."""
    from scipy.special import ellipe, ellipkm1
    dz = x_z - y_z
    dz2 = dz * dz
    plus2 = (x_r + y_r) ** 2 + dz2
    minus2 = (x_r - y_r) ** 2 + dz2
    complement = minus2 / plus2                          # 1 - m, cancellation-free near the ring
    k = ellipkm1(complement)
    plus = np.sqrt(plus2)
    if cosine:
        m = np.clip(4.0 * x_r * y_r / plus2, 0.0, 1.0)
        series = m <= RING_SERIES_M
        e = ellipe(m)
        moment = np.where(series, (0.125 / plus) * m * (1.0 + m * (0.75 + m * (75.0 / 128.0))),
                          (2.0 / math.pi) * ((2.0 - m) * k - 2.0 * e) / (np.where(series, 1.0, m) * plus))
        if not field:
            return moment, None, None
        excess = np.where(series, 0.25 * math.pi * m * (0.375 + m * (3.0 / 32.0 + m * (45.0 / 1024.0))),
                          (e - complement * k) / np.where(series, 1.0, m) - 0.5 * e)      # Q = D - E / 2
        scale = (2.0 / math.pi) / (plus * minus2)
        return moment, -scale * (y_r * e - 2.0 * x_r * excess), 2.0 * scale * dz * excess
    mean = (2.0 / math.pi) * k / plus
    if not field:
        return mean, None, None
    m = np.clip(4.0 * x_r * y_r / plus2, 0.0, 1.0)
    e = ellipe(m)
    series = m <= RING_SERIES_M
    ratio = np.where(series, 0.25 * math.pi * (1.0 + m * (0.125 + m * (3.0 / 64.0))),
                     (e - complement * k) / np.where(series, 1.0, m))      # D = (E - (1 - m) K) / m
    f_r = ((2.0 / math.pi) * (k * (x_r + y_r) - 2.0 * y_r * ratio * (y_r * y_r - x_r * x_r + dz2) / minus2)
           / (plus2 * plus))
    f_z = (2.0 / math.pi) * dz * e / (plus * minus2)
    return mean, f_r, f_z


def ring_integrals(x, ends, field=False, cosine=False, on_panel=False) -> tuple:
    """(I (p,), F (p, 2) or None) of ring panels ends (p, 2, 2) ((r, z) segments) at points x (p, 2) (r, z), paired:
    I = int_j 2 pi r' f ds' (the integral of 1 / |x - y| over the ring surface), F = -grad_x I, by subtracting the
    logarithm (module header): the remainder on the 'ring' rule, 2 x the 2D segment integrals of ln rho analytic.
    cosine: I of the cos(phi) moment f1, F = -(1 / r) grad (r I) (module header). on_panel: every point lies on its
    panel, F the principal value (the normal part of the subtracted 2D field, -n theta with theta = +-pi there,
    dropped)."""
    bary, weights = rule(2, 'ring')
    y = _points(bary, ends)                                              # (p, q, 2)
    side = ends[:, 1] - ends[:, 0]
    length = np.sqrt(_dot(side, side))
    log_single, log_field = segment_integrals(x, ends, field)
    separation = x[:, None, :] - y
    distance2 = np.sum(separation * separation, axis=-1)
    mean, f_r, f_z = ring_kernel(x[:, 0, None], x[:, 1, None], y[..., 0], y[..., 1], field, cosine)
    ring = (2.0 * math.pi) * y[..., 0]
    single = ((ring * mean + np.log(distance2)) @ weights) * length - 2.0 * log_single   # ln rho^2 = 2 ln rho
    if not field:
        return single, None
    if on_panel:
        normal = np.column_stack([-side[:, 1], side[:, 0]]) / length[:, None]
        log_field = log_field - _dot(log_field, normal)[:, None] * normal
    inverse = 2.0 / distance2
    radial = ring * f_r - separation[..., 0] * inverse
    curvature = None
    if cosine:   # the second logarithm of the radial part, ln rho / r (module header)
        curvature = np.where(x[:, 0] >= length, 1.0 / np.maximum(x[:, 0], length), 0.0)
        radial -= (0.5 * curvature)[:, None] * np.log(distance2)
    remainder = np.stack([radial @ weights, (ring * f_z - separation[..., 1] * inverse) @ weights], axis=-1)
    total = remainder * length[:, None] + 2.0 * log_field
    if curvature is not None:
        total[:, 0] += curvature * log_single
    return single, total


def panel_integrals(x, corners, field=False, ring=False, cosine=False) -> tuple:
    """triangle_integrals or segment_integrals by the panels' dimension; ring: ring_integrals (cosine: of f1)."""
    if ring:
        return ring_integrals(x, corners, field, cosine)
    if cosine:
        raise ValueError('the cosine kernel is a ring-panel kernel')
    return (triangle_integrals if corners.shape[2] == 3 else segment_integrals)(x, corners, field)


def _kernel(r2, dimensions):
    """K of squared distances: 1 / r (3D), ln r (2D)."""
    return 1.0 / np.sqrt(r2) if dimensions == 3 else 0.5 * np.log(r2)


def _pair_kernel(panels, r2, x, y, cosine=False):
    """K of point pairs x, y (..., d) (broadcast) with squared distances r2: _kernel, ring panels the mean inverse
    distance f of x to the ring through y (r2 unused; cosine: the cos(phi) moment f1)."""
    if panels.axisymmetric:
        return ring_kernel(x[..., 0], x[..., 1], y[..., 0], y[..., 1], cosine=cosine)[0]
    if cosine:
        raise ValueError('the cosine kernel is a ring-panel kernel')
    return _kernel(r2, panels.dimensions)


def _inner_points(panels) -> int:
    """Kernel evaluations of one analytic inner integral: 1 (closed form), ring panels RING_INNER_POINTS."""
    return RING_INNER_POINTS if panels.axisymmetric else 1


def _radial_weights(panels, index, points, weights):
    """weights (q,) of points (k, q, d) on panels `index`, ring panels times r / r_c (the measure 2 pi r ds over the
    panel's 2 pi r_c L)."""
    if not panels.axisymmetric:
        return np.broadcast_to(weights, points.shape[:2])
    return weights * points[..., 0] / panels.centroid[index, 0][:, None]


def _potential_shapes(panels, index, bary) -> np.ndarray:
    """(k, q, 2) corner functions r_c psi_c / r of an A_phi trace on ring panels `index` at the barycentrics (q, 2) of
    interior points, psi = (1 - a, a) with the swept area fraction a (module header)."""
    radius = panels.corners[index][:, :, 0]
    start, end = radius[:, 0, None], radius[:, 1, None]
    t = bary[None, :, 1]
    local = start + (end - start) * t
    area = t * (2.0 * start + (end - start) * t) / (start + end)
    return np.stack([start * (1.0 - area) / local, end * area / local], axis=-1)


def _axis_factors(panels) -> np.ndarray:
    """(n,) int r^2 ds / (r_c^2 L) of ring panels: a kernel growing like r over the panel (f1 near the axis) against its
    centroid rule (module header); 1 + O((L / r_c)^2) off the axis, below that rule's own error."""
    start, end = panels.corners[:, 0, 0], panels.corners[:, 1, 0]
    return (start * start + start * end + end * end) / (3.0 * panels.centroid[:, 0] ** 2)


def _batches(count, per_pair):
    step = max(1, LISTED_VALUES // max(int(per_pair), 1))
    for low in range(0, int(count), step):
        yield slice(low, min(int(count), low + step))


# ---- Galerkin pair integrals of listed (target, source) pairs ----
def _product_pairs(target, source, rows, columns, cosine=False):
    """a_i a_j sum_ab w_a w_b K(x_a, y_b) on the 'middle' rule of both panels (ring panels: the weights x r / r_c;
    cosine: f1)."""
    dimensions = target.dimensions
    bary, weights = rule(dimensions, 'middle')
    pair_weights = np.outer(weights, weights)
    out = np.empty(rows.size)
    for part in _batches(rows.size, weights.size ** 2):
        x = _points(bary, target.corners[rows[part]])
        y = _points(bary, source.corners[columns[part]])
        if target.axisymmetric:
            values = _pair_kernel(target, None, x[:, :, None, :], y[:, None, :, :], cosine)
            out[part] = np.einsum('kab,ka,kb->k', values, _radial_weights(target, rows[part], x, weights),
                                  _radial_weights(source, columns[part], y, weights))
            continue
        delta = x[:, :, None, :] - y[:, None, :, :]
        values = _kernel(np.sum(delta * delta, axis=-1), dimensions)
        out[part] = np.einsum('kab,ab->k', values, pair_weights)
    return out * target.measure[rows] * source.measure[columns]


def _analytic_pairs(target, source, rows, columns, tier, cosine=False):
    """a_i sum_a w_a I_j(x_a) on rule `tier` of panel i (the inner integral analytic; ring panels: ring_integrals, the
    weights x r / r_c; cosine: of f1)."""
    dimensions = target.dimensions
    bary, weights = rule(dimensions, tier)
    q = weights.size
    out = np.empty(rows.size)
    for part in _batches(rows.size, q * _inner_points(source)):
        points = _points(bary, target.corners[rows[part]])
        inner, _ = panel_integrals(points.reshape(-1, dimensions), np.repeat(source.corners[columns[part]], q, axis=0),
                                   ring=source.axisymmetric, cosine=cosine)
        out[part] = np.einsum('kq,kq->k', inner.reshape(-1, q), _radial_weights(target, rows[part], points, weights))
    return out * target.measure[rows]


def _self_integrals(panels, rows, cosine=False):
    """int_i int_i K of panels `rows`: 3D the 'self' rule x analytic, planar 2D exactly L^2 (ln L - 3/2), ring panels
    the 'self' rule x ring_integrals (cosine: of f1)."""
    if panels.dimensions == 2 and not panels.axisymmetric:
        length = panels.measure[rows]
        return length * length * (np.log(length) - 1.5)
    return _analytic_pairs(panels, panels, rows, rows, 'self', cosine)


def _pair_block(target, source, low, high, own, out, scale, counts, lower=True, cosine=False, axis_moments=False):
    """out (high - low, end) += scale x I(target rows low..high, source panels 0..end): far entries by the centroid
    rule, entries below FAR_FACTOR by their tier (module header); lower: end = high and only i >= j are listed (the
    rest stays the centroid rule), else end = every source panel and every near pair is listed. cosine: ring panels'
    cos(phi) moment f1 in place of f; axis_moments: its centroid rule x _axis_factors of both panels."""
    dimensions = target.dimensions
    end = high if lower else source.count
    centroid_t, centroid_s = target.centroid[low:high], source.centroid[:end]
    r2 = np.zeros(out.shape)
    for axis in range(dimensions):
        difference = centroid_t[:, axis, None] - centroid_s[None, :, axis]
        r2 += difference * difference
        del difference
    size = np.maximum(target.diameter[low:high, None], source.diameter[None, :end])
    ratio2 = r2 / (size * size)
    del size
    with np.errstate(divide='ignore', invalid='ignore'):
        values = _pair_kernel(target, r2, centroid_t[:, None, :], centroid_s[None, :, :], cosine)
    del r2
    values *= target.measure[low:high, None]
    values *= source.measure[None, :end]
    if axis_moments:
        values *= _axis_factors(target)[low:high, None]
        values *= _axis_factors(source)[None, :end]
    row_index = np.arange(low, high)
    listed = ratio2 < FAR_FACTOR * FAR_FACTOR
    if lower:
        listed &= np.arange(end)[None, :] <= row_index[:, None]
    local, columns = np.nonzero(listed)
    del listed
    tier_ratio = np.sqrt(ratio2[local, columns])
    del ratio2
    rows = local + low
    diagonal = (columns == rows) if own else np.zeros(rows.size, dtype=bool)
    values[local, columns] = _tier_values(target, source, rows, columns, tier_ratio, diagonal, counts, cosine)
    values *= scale
    out += values


def _tier_values(target, source, rows, columns, tier_ratio, diagonal, counts, cosine=False) -> np.ndarray:
    """(m,) I_ij of listed pairs below FAR_FACTOR (target rows[k], source columns[k]; tier_ratio: centroid distance /
    max(d_i, d_j); diagonal: the 'self' pairs) by their tier (module header). counts (dict, updated): pairs per tier.
    cosine: ring panels' f1."""
    out = np.empty(rows.size)
    groups = {'self': diagonal, 'touch': (tier_ratio < TOUCH_FACTOR) & ~diagonal,
              'near': (tier_ratio >= TOUCH_FACTOR) & (tier_ratio < NEAR_FACTOR), 'middle': tier_ratio >= NEAR_FACTOR}
    for tier, mask in groups.items():
        if not mask.any():
            continue
        pick_rows, pick_columns = rows[mask], columns[mask]
        if tier == 'self':
            out[mask] = _self_integrals(target, pick_rows, cosine)
        elif tier == 'middle':
            out[mask] = _product_pairs(target, source, pick_rows, pick_columns, cosine)
        else:
            out[mask] = _analytic_pairs(target, source, pick_rows, pick_columns, tier, cosine)
        counts[tier] = counts.get(tier, 0) + int(mask.sum())
    return out


def _listed_integrals(target, source, rows, columns, own, counts) -> np.ndarray:
    """(m,) I_ij of listed (target rows[k], source columns[k]) pairs: the centroid rule from FAR_FACTOR on, nearer
    pairs by their tier (_tier_values); own: the sources are the targets (rows == columns takes the 'self' tier)."""
    dimensions = target.dimensions
    r2 = np.zeros(rows.size)
    for axis in range(dimensions):
        difference = target.centroid[rows, axis] - source.centroid[columns, axis]
        r2 += difference * difference
    size = np.maximum(target.diameter[rows], source.diameter[columns])
    ratio2 = r2 / (size * size)
    with np.errstate(divide='ignore', invalid='ignore'):
        values = _pair_kernel(target, r2, target.centroid[rows], source.centroid[columns])
    values *= target.measure[rows] * source.measure[columns]
    listed = np.flatnonzero(ratio2 < FAR_FACTOR * FAR_FACTOR)
    if listed.size:
        pick_rows, pick_columns = rows[listed], columns[listed]
        diagonal = (pick_rows == pick_columns) if own else np.zeros(listed.size, dtype=bool)
        values[listed] = _tier_values(target, source, pick_rows, pick_columns, np.sqrt(ratio2[listed]), diagonal,
                                      counts)
    return values


def galerkin_lower(panels, *, scale, image=None, shift=0.0, counts=None) -> np.ndarray:
    """C-ordered float64 (n, n) whose lower triangle (i >= j) is A_ij = scale (I_ij + sum_s sign_s I^s_ij) + shift a_i
    a_j (I^s the image panels' integrals, `image` as signed_images takes it); the strict upper triangle holds
    unspecified values. counts (dict, updated): listed pairs per tier."""
    images = signed_images(panels, image)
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
        for mirrored, sign in images:
            _pair_block(panels, mirrored, low, high, False, out, sign * float(scale), counts)
    return matrix


def galerkin_entries(panels, rows, columns, *, scale, image=None, shift=0.0, counts=None) -> np.ndarray:
    """(m,) float64 A_ij of galerkin_lower (same scale, image, shift) of listed panel pairs, panel rows[k] the target
    (outer rule) and columns[k] the source, each by the tier of galerkin_lower (whose lower triangle i >= j holds
    exactly these pairs), in batches of CHUNK_VALUES pairs. The entry generator of
    fem.bem_hmatrix (near blocks and the ACA rows / columns). counts (dict, updated): listed pairs per tier."""
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    columns = np.asarray(columns, dtype=np.int64).reshape(-1)
    if rows.size != columns.size:
        raise ValueError(f'galerkin_entries: {rows.size} rows but {columns.size} columns')
    images = signed_images(panels, image)
    counts = {} if counts is None else counts
    out = np.empty(rows.size)
    for low in range(0, rows.size, CHUNK_VALUES):
        part = slice(low, min(rows.size, low + CHUNK_VALUES))
        pick_rows, pick_columns = rows[part], columns[part]
        values = _listed_integrals(panels, panels, pick_rows, pick_columns, True, counts)
        for mirrored, sign in images:
            values += sign * _listed_integrals(panels, mirrored, pick_rows, pick_columns, False, counts)
        values *= float(scale)
        if shift:
            values += float(shift) * panels.measure[pick_rows] * panels.measure[pick_columns]
        out[part] = values
    return out


def galerkin_rows(target, source, low, high, *, own, counts=None, cosine=False, axis_moments=False) -> np.ndarray:
    """C-ordered float64 (high - low, source.count) of the unit-kernel Galerkin integrals I_ij = int_i int_j K (K = 1 / r
    in 3D and on rings (f, measures 2 pi r ds), ln r in 2D) of target panels low..high against every source panel, all
    tiers listed (module header); own: the sources are the targets (their diagonal takes the 'self' tier). cosine
    (ring panels only): the cos(phi) moment f1 (Maue's hypersingular kernel, the single layer of A_phi: module header),
    axis_moments with it: far pairs by the panels' second radial moments (A_phi). counts (dict, updated): listed pairs
    per tier."""
    if target.axisymmetric != source.axisymmetric:
        raise ValueError('galerkin_rows: ring panels pair with ring panels only')
    if cosine and not target.axisymmetric:
        raise ValueError('galerkin_rows: the cosine kernel is a ring-panel kernel')
    if axis_moments and not cosine:
        raise ValueError('galerkin_rows: axis_moments belong to the cosine kernel (the plain mean is finite on the '
                         'axis)')
    out = np.zeros((high - low, source.count))
    _pair_block(target, source, low, high, own, out, 1.0, {} if counts is None else counts, lower=False,
                cosine=cosine, axis_moments=axis_moments)
    return out


# ---- P1 traces: double layer, surface curls, mass (fem.bem_coupling) ----
# A P1 trace is linear on each flat panel: u = sum_c u_c lambda_c with the panel's barycentric (2D: end) functions;
# corner_dofs (n, k) number the corners in a trace numbering of n_dofs. Normals follow the corner order: 3D the
# counter-clockwise normal (c1 - c0) x (c2 - c0), 2D the left normal (-t_y, t_x) of t = (c1 - c0) / L, as
# triangle_integrals / segment_integrals use them; a coupling orients every panel outward (fem.bem_coupling). Ring
# panels: the same (r, z) segments, every integral over the ring surface (dS = 2 pi r ds); their double layer is
# _ring_double_layer_rows (module header).
# Double layer of a linear density on a flat panel (unit kernel: x 1 / (4 pi) in 3D, 1 / (2 pi) in 2D is the double
# layer of the Laplace kernel): with w = (x - y_0).n (constant on the panel), F = int R / r^d of the panel integrals,
# its normal part F.n = int w / r^d and in-plane part F_t = int (p - y) / r^d (p = x projected on the plane):
#   int lambda_c(y) w / r^d dS_y = lambda_c(x) F.n - w grad lambda_c . F_t   (lambda_c linear, its gradient in-plane),
# 0 for points in the panel's plane (the principal value on the panel; the kernel vanishes off it in that plane).
IN_PLANE_RTOL = 1e-10   # |w| below this x the panel diameter: a point in the panel's plane (double layer 0)


def panel_normals(panels) -> np.ndarray:
    """(n, d) unit normals of the corner order (module comment above)."""
    return _corner_normals(panels.corners)


def _corner_normals(corners) -> np.ndarray:
    if corners.shape[2] == 3:
        normal = _cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        return normal / np.sqrt(_dot(normal, normal))[:, None]
    side = corners[:, 1] - corners[:, 0]
    tangent = side / np.sqrt(_dot(side, side))[:, None]
    return np.stack([-tangent[:, 1], tangent[:, 0]], axis=-1)


def _corner_gradients(corners) -> np.ndarray:
    """(p, k, d) in-plane gradients of the corner functions of flat panels (p, k, d)."""
    if corners.shape[2] == 3:
        normal = _cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        double_area2 = _dot(normal, normal)
        # grad lambda_i = n x e_i / (2 A), e_i = c_{i+2} - c_{i+1}; with n = N / |N|, 2 A = |N|: N x e_i / |N|^2
        return np.stack([_cross(normal, corners[:, (i + 2) % 3] - corners[:, (i + 1) % 3]) / double_area2[:, None]
                         for i in range(3)], axis=1)
    side = corners[:, 1] - corners[:, 0]
    slope = side / _dot(side, side)[:, None]   # t / L
    return np.stack([-slope, slope], axis=1)


def linear_double_layer(x, corners) -> np.ndarray:
    """(p, k) int_j lambda_c(y) (x - y).n_j / r^d dS_y of flat panels corners (p, k, d) (n_j of the corner order) at
    points x (p, d), paired (module comment above); 0 for points in the panel's plane."""
    _, field = panel_integrals(x, corners, True)
    normal = _corner_normals(corners)
    w = _dot(x - corners[:, 0], normal)
    normal_part = _dot(field, normal)
    tangential = field - normal_part[:, None] * normal
    gradients = _corner_gradients(corners)
    values = 1.0 / corners.shape[1] + np.einsum('pkd,pd->pk', gradients, x - corners.mean(axis=1))
    out = values * normal_part[:, None] - w[:, None] * np.einsum('pkd,pd->pk', gradients, tangential)
    edges = corners[:, (*range(1, corners.shape[1]), 0)] - corners
    diameter = np.sqrt(np.max(np.sum(edges * edges, axis=-1), axis=1))
    out[np.abs(w) <= IN_PLANE_RTOL * diameter] = 0.0
    return out


def _incidence(corner_dofs, n_dofs, weights):
    """CSR (n, n_dofs) with weights (n, k) at (j, corner_dofs[j, c]) (the corners of a panel are distinct dofs)."""
    from scipy.sparse import csr_matrix
    corner_dofs = np.asarray(corner_dofs, dtype=np.int64)
    n, k = corner_dofs.shape
    return csr_matrix((np.asarray(weights, dtype=np.float64).ravel(),
                       (np.repeat(np.arange(n, dtype=np.int64), k), corner_dofs.ravel())), shape=(n, int(n_dofs)))


def corner_moments(panels, vector_potential=False) -> np.ndarray:
    """(n, k) int_j lambda_c dS of each panel corner: measure / k on flat panels, ring panels 2 pi L (2 r_c + r_o) / 6
    (r_c the corner's radius, r_o the other end's: the ring area weights the outer end more); vector_potential (ring
    panels): of the A_phi corner functions, 2 pi r_c L (r_c + 2 r_o) / (3 (r_c + r_o))."""
    if vector_potential:
        _require_rings(panels)
        radius = panels.corners[:, :, 0]
        other = radius[:, ::-1]
        return ((2.0 * math.pi / 3.0) * panels.diameter[:, None] * radius * (radius + 2.0 * other)
                / (radius + other))
    if panels.axisymmetric:
        radius = panels.corners[:, :, 0]
        scale = (math.pi / 3.0) * panels.diameter
        return np.stack([scale * (2.0 * radius[:, 0] + radius[:, 1]), scale * (radius[:, 0] + 2.0 * radius[:, 1])],
                        axis=1)
    k = panels.corners.shape[1]
    return np.repeat((panels.measure / k)[:, None], k, axis=1)


def _require_rings(panels) -> None:
    if not panels.axisymmetric:
        raise ValueError('the A_phi (vector_potential) trace needs ring panels')


def trace_mass(panels, corner_dofs, n_dofs, vector_potential=False):
    """CSR (n, n_dofs) M_jc = int_j lambda_c dS (P0 test x P1 trial: corner_moments)."""
    return _incidence(corner_dofs, n_dofs, corner_moments(panels, vector_potential))


def surface_curls(panels, corner_dofs, n_dofs, vector_potential=False) -> tuple:
    """CSRs (n, n_dofs), one per component, of the surface curl of the P1 trace on each flat panel: 3D n x grad
    lambda_i = (c_{i+1} - c_{i+2}) / (2 A) (three components), 2D the tangential derivative d lambda / ds along the
    corner order (one: -1 / L, +1 / L; ring panels: the e_phi component of the 3D curl, module header). Constant per
    panel; a trace constant on a panel set has curl 0. vector_potential (ring panels, one component): B_n = (1 / r)
    d(r A_phi)/ds, the flux 2 pi (r_1 u_1 - r_0 u_0) through the panel over its area (module header)."""
    corners = panels.corners
    if vector_potential:
        _require_rings(panels)
        weights = 2.0 * math.pi * corners[:, :, 0] / panels.measure[:, None]
        return (_incidence(corner_dofs, n_dofs, weights * np.array([-1.0, 1.0])),)
    if corners.shape[2] == 2:
        inverse = 1.0 / panels.diameter   # the length (a ring panel's measure is its ring area)
        return (_incidence(corner_dofs, n_dofs, np.stack([-inverse, inverse], axis=1)),)
    double_area = 2.0 * panels.measure
    curls = np.stack([(corners[:, (i + 1) % 3] - corners[:, (i + 2) % 3]) / double_area[:, None] for i in range(3)],
                     axis=1)   # (n, 3 corners, 3 components)
    return tuple(_incidence(corner_dofs, n_dofs, curls[:, :, axis]) for axis in range(3))


def double_layer_rows(target, source, source_dofs, n_dofs, low, high, *, own, counts=None,
                      vector_potential=False) -> np.ndarray:
    """C-ordered float64 (high - low, n_dofs): row i = int_{target i} sum_j int_{source j} lambda_c(y) (x - y).n_j /
    r^d dS_y dS_x summed into the trace dofs source_dofs[j, c] (P0 test, P1 trial, unit kernel: module comment above);
    far pairs (>= FAR_FACTOR) by the centroid rule (lambda = 1 / k), nearer ones by the 'touch' / 'near' rule on panel
    i x the analytic inner integral (linear_double_layer); own: the sources are the targets (their diagonal is 0, a
    panel sees itself in its plane). counts (dict, updated): listed pairs per tier ('dl_touch', 'dl_near'; ring panels
    also 'dl_self'). Ring panels: _ring_double_layer_rows (unit kernel d/dn_y 1 / |x - y| over the ring surfaces;
    vector_potential: the kernel (1 / r') d(r' f1)/dn_y and the corner functions of an A_phi trace, module header)."""
    if target.axisymmetric != source.axisymmetric:
        raise ValueError('double_layer_rows: ring panels pair with ring panels only')
    counts = {} if counts is None else counts
    if vector_potential:
        _require_rings(source)
    if source.axisymmetric:
        return _ring_double_layer_rows(target, source, source_dofs, n_dofs, low, high, own, counts, vector_potential)
    dimensions, k = target.dimensions, source.corners.shape[1]
    source_dofs = np.asarray(source_dofs, dtype=np.int64)
    rows = high - low
    normal = panel_normals(source)
    centroid_t = target.centroid[low:high]
    r2 = np.zeros((rows, source.count))
    w = np.zeros((rows, source.count))
    for axis in range(dimensions):
        difference = centroid_t[:, axis, None] - source.centroid[None, :, axis]
        r2 += difference * difference
        w += difference * normal[None, :, axis]
        del difference
    size = np.maximum(target.diameter[low:high, None], source.diameter[None, :])
    ratio2 = r2 / (size * size)
    del size
    with np.errstate(divide='ignore', invalid='ignore'):
        kernel = w / (r2 * np.sqrt(r2) if dimensions == 3 else r2)
    del w, r2
    kernel *= target.measure[low:high, None]
    kernel *= (source.measure / k)[None, :]
    listed = ratio2 < FAR_FACTOR * FAR_FACTOR
    kernel[listed] = 0.0
    incidence = _incidence(source_dofs, n_dofs, np.ones(source_dofs.shape))
    out = np.ascontiguousarray((incidence.T @ kernel.T).T)
    del kernel
    local, columns = np.nonzero(listed)
    del listed
    tier_ratio = np.sqrt(ratio2[local, columns])
    del ratio2
    if own:
        keep = columns != local + low
        local, columns, tier_ratio = local[keep], columns[keep], tier_ratio[keep]
    if not local.size:
        return out
    exact = np.empty((local.size, k))
    for tier, mask in (('touch', tier_ratio < TOUCH_FACTOR), ('near', tier_ratio >= TOUCH_FACTOR)):
        pick = np.flatnonzero(mask)
        if not pick.size:
            continue
        counts[f'dl_{tier}'] = counts.get(f'dl_{tier}', 0) + int(pick.size)
        bary, weights = rule(dimensions, tier)
        q = weights.size
        for part in _batches(pick.size, q):
            index = pick[part]
            x = _points(bary, target.corners[local[index] + low]).reshape(-1, dimensions)
            values = linear_double_layer(x, np.repeat(source.corners[columns[index]], q, axis=0))
            exact[index] = (np.einsum('mqk,q->mk', values.reshape(-1, q, k), weights)
                            * target.measure[local[index] + low][:, None])
    flat = local[:, None] * int(n_dofs) + source_dofs[columns]
    out += np.bincount(flat.ravel(), weights=exact.ravel(), minlength=rows * int(n_dofs)).reshape(rows, int(n_dofs))
    return out


def _ring_double_layer_rows(target, source, source_dofs, n_dofs, low, high, own, counts,
                            vector_potential=False) -> np.ndarray:
    """double_layer_rows of ring panels (module header): far pairs (>= FAR_FACTOR) measure_i x corner_moments x
    df/dn_y at the centroids; nearer ones -int_j lambda_c n_j . F_i(y) 2 pi r ds by the 'self' (own diagonal, F_i the
    principal value), 'touch' or 'near' rule on the source panel j x ring_integrals of the target panel i.
    vector_potential: f1 with its curl-form F, the A_phi corner functions, and in far pairs the second radial moments
    (the target's _axis_factors; the axial part of F grows like r over the source: int lambda_c r dS / r_c = pi r_c' L,
    r_c' the corner's radius)."""
    source_dofs = np.asarray(source_dofs, dtype=np.int64)
    rows = high - low
    normal = panel_normals(source)
    moments = corner_moments(source, vector_potential)
    centroid_t = target.centroid[low:high]
    r2 = np.zeros((rows, source.count))
    for axis in range(2):
        difference = centroid_t[:, axis, None] - source.centroid[None, :, axis]
        r2 += difference * difference
        del difference
    size = np.maximum(target.diameter[low:high, None], source.diameter[None, :])
    ratio2 = r2 / (size * size)
    del size, r2
    with np.errstate(divide='ignore', invalid='ignore'):   # coincident centroids (listed: zeroed below)
        # f symmetric: F of the swapped points is -grad of the source ring coordinates, df/dn_y = -n_j . F
        _, swapped_r, swapped_z = ring_kernel(source.centroid[None, :, 0], source.centroid[None, :, 1],
                                              centroid_t[:, 0, None], centroid_t[:, 1, None], True, vector_potential)
        swapped_r *= normal[None, :, 0]
        swapped_z *= normal[None, :, 1]
        far = -target.measure[low:high, None]
        if vector_potential:
            far = far * _axis_factors(target)[low:high, None]
        else:
            swapped_r += swapped_z
            swapped_z = None
        swapped_r *= far
    listed = ratio2 < FAR_FACTOR * FAR_FACTOR
    swapped_r[listed] = 0.0
    out = np.ascontiguousarray((_incidence(source_dofs, n_dofs, moments).T @ swapped_r.T).T)
    del swapped_r
    if vector_potential:
        swapped_z *= far
        swapped_z[listed] = 0.0
        axial = math.pi * source.diameter[:, None] * source.corners[:, :, 0]
        out += (_incidence(source_dofs, n_dofs, axial).T @ swapped_z.T).T
    del swapped_z
    local, columns = np.nonzero(listed)
    del listed
    tier_ratio = np.sqrt(ratio2[local, columns])
    del ratio2
    if not local.size:
        return out
    diagonal = (columns == local + low) if own else np.zeros(local.size, dtype=bool)
    exact = np.empty((local.size, 2))
    groups = (('self', diagonal), ('touch', (tier_ratio < TOUCH_FACTOR) & ~diagonal),
              ('near', (tier_ratio >= TOUCH_FACTOR) & ~diagonal))
    for tier, mask in groups:
        pick = np.flatnonzero(mask)
        if not pick.size:
            continue
        counts[f'dl_{tier}'] = counts.get(f'dl_{tier}', 0) + int(pick.size)
        bary, weights = rule(2, tier)
        q = weights.size
        for part in _batches(pick.size, q * RING_INNER_POINTS):
            index = pick[part]
            sources, targets = columns[index], local[index] + low
            y = _points(bary, source.corners[sources])                          # (m, q, 2)
            _, field = ring_integrals(y.reshape(-1, 2), np.repeat(target.corners[targets], q, axis=0), True,
                                      cosine=vector_potential, on_panel=tier == 'self')
            derivative = -np.einsum('mqd,md->mq', field.reshape(-1, q, 2), normal[sources])   # dI_i/dn_y
            quadrature = _radial_weights(source, sources, y, weights) * derivative
            corner = (np.einsum('mq,mqc->mc', quadrature, _potential_shapes(source, sources, bary))
                      if vector_potential else quadrature @ bary)
            exact[index] = corner * source.measure[sources][:, None]
    flat = local[:, None] * int(n_dofs) + source_dofs[columns]
    out += np.bincount(flat.ravel(), weights=exact.ravel(), minlength=rows * int(n_dofs)).reshape(rows, int(n_dofs))
    return out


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
def _point_kernel(panels, x, y, separation, distance2) -> tuple:
    """(K, [F components]) per unit source measure of points x against source points y (..., d), broadcast
    (separation = x - y, distance2 its square): K and R / r^d (3D 1 / r^3, 2D 1 / r^2), ring panels f and -grad_x f
    (ring_kernel)."""
    if panels.axisymmetric:
        mean, f_r, f_z = ring_kernel(x[..., 0], x[..., 1], y[..., 0], y[..., 1], True)
        return mean, [f_r, f_z]
    dimensions = panels.dimensions
    scale = 1.0 / (distance2 * np.sqrt(distance2) if dimensions == 3 else distance2)
    return _kernel(distance2, dimensions), [separation[..., axis] * scale for axis in range(dimensions)]


def _point_pair_integrals(panels, x, rows, columns, near) -> tuple:
    """(I (m,), F (m, d)) of listed (point x[rows[k]], panel columns[k]) pairs below FAR_FACTOR diameters: the
    analytic integrals where `near` (below NEAR_FACTOR; ring panels ring_integrals), else the 'middle' rule (x the
    panel measure; ring panels the weights x r / r_c): the tiers of _point_block and point_entries."""
    dimensions = panels.dimensions
    exact = np.empty(rows.size)
    exact_field = np.empty((rows.size, dimensions))
    pick = np.flatnonzero(near)
    for part in _batches(pick.size, _inner_points(panels)):
        index = pick[part]
        exact[index], exact_field[index] = panel_integrals(x[rows[index]], panels.corners[columns[index]], True,
                                                           ring=panels.axisymmetric)
    pick = np.flatnonzero(~near)
    bary, weights = rule(dimensions, 'middle')
    for part in _batches(pick.size, weights.size):
        index = pick[part]
        y = _points(bary, panels.corners[columns[index]])                  # (k, q, d)
        target = x[rows[index], None, :]
        separation = target - y
        distance2 = np.sum(separation * separation, axis=-1)
        measure = panels.measure[columns[index]]
        quadrature = _radial_weights(panels, columns[index], y, weights)    # (k, q)
        kernel, parts = _point_kernel(panels, target, y, separation, distance2)
        exact[index] = np.einsum('kq,kq->k', kernel, quadrature) * measure
        exact_field[index] = (np.stack([np.einsum('kq,kq->k', component, quadrature) for component in parts], axis=-1)
                              * measure[:, None])
    return exact, exact_field


def _point_block(panels, density, x, potential, field):
    """potential (p,) += sum_j density_j I_j(x), field (p, d) += sum_j density_j F_j(x): far panels by the centroid,
    nearer ones by _point_pair_integrals."""
    dimensions = panels.dimensions
    delta = [x[:, axis, None] - panels.centroid[None, :, axis] for axis in range(dimensions)]
    r2 = sum(component * component for component in delta)
    with np.errstate(divide='ignore', invalid='ignore'):
        if panels.axisymmetric:
            del delta
            values, f_r, f_z = ring_kernel(x[:, 0, None], x[:, 1, None], panels.centroid[None, :, 0],
                                           panels.centroid[None, :, 1], True)
            components = [f_r, f_z]
            del f_r, f_z
        else:
            values = _kernel(r2, dimensions)
            weight = 1.0 / (r2 * np.sqrt(r2) if dimensions == 3 else r2)
            components = [component * weight for component in delta]
            del delta, weight
    values *= panels.measure[None, :]
    for component in components:
        component *= panels.measure[None, :]
    ratio2 = r2 / (panels.diameter * panels.diameter)[None, :]
    del r2
    rows, columns = np.nonzero(ratio2 < FAR_FACTOR * FAR_FACTOR)
    near = ratio2[rows, columns] < NEAR_FACTOR * NEAR_FACTOR
    del ratio2
    if rows.size:
        exact, exact_field = _point_pair_integrals(panels, x, rows, columns, near)
        values[rows, columns] = exact
        for axis in range(dimensions):
            components[axis][rows, columns] = exact_field[:, axis]
    potential += values @ density
    for axis in range(dimensions):
        field[:, axis] += components[axis] @ density


def _listed_point_values(panels, points, rows, columns) -> tuple:
    """(I (m,), F (m, d)) of listed (point rows[k], panel columns[k]) pairs by the tiers of _point_block."""
    delta = points[rows] - panels.centroid[columns]
    r2 = np.sum(delta * delta, axis=1)
    measure = panels.measure[columns]
    with np.errstate(divide='ignore', invalid='ignore'):
        kernel, parts = _point_kernel(panels, points[rows], panels.centroid[columns], delta, r2)
    values = kernel * measure
    field = np.stack(parts, axis=-1) * measure[:, None]
    ratio2 = r2 / (panels.diameter[columns] * panels.diameter[columns])
    listed = np.flatnonzero(ratio2 < FAR_FACTOR * FAR_FACTOR)
    if listed.size:
        values[listed], field[listed] = _point_pair_integrals(
            panels, points, rows[listed], columns[listed], ratio2[listed] < NEAR_FACTOR * NEAR_FACTOR)
    return values, field


def point_entries(panels, points, rows, columns, *, image=None, shift=0.0) -> tuple:
    """(P (m,), F (m, d)) of listed (point rows[k], panel columns[k]) pairs, P = I_j + sum_s sign_s I^s_j + shift a_j
    and F = F_j + sum_s sign_s F^s_j at points (p, d) off the panels (signed_images of `image`), by the tiers of
    point_sums (so sum_j P density_j = point_sums' potential + shift sum_j a_j density_j), in batches of CHUNK_VALUES
    pairs. The entry generator of fem.bem_hmatrix.point_sums_hmatrix."""
    points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, panels.dimensions)
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    columns = np.asarray(columns, dtype=np.int64).reshape(-1)
    if rows.size != columns.size:
        raise ValueError(f'point_entries: {rows.size} rows but {columns.size} columns')
    images = signed_images(panels, image)
    potential = np.empty(rows.size)
    field = np.empty((rows.size, panels.dimensions))
    for low in range(0, rows.size, CHUNK_VALUES):
        part = slice(low, min(rows.size, low + CHUNK_VALUES))
        pick_rows, pick_columns = rows[part], columns[part]
        potential[part], field[part] = _listed_point_values(panels, points, pick_rows, pick_columns)
        for mirrored, sign in images:
            values, gradient = _listed_point_values(mirrored, points, pick_rows, pick_columns)
            potential[part] += sign * values
            field[part] += sign * gradient
        if shift:
            potential[part] += float(shift) * panels.measure[pick_columns]
    return potential, field


def point_sums(panels, density, points, image=None) -> tuple:
    """(sum_j density_j (I_j + sum_s sign_s I^s_j) (p,), the same of F_j (p, d)) at points (p, d) off the panels (I^s,
    F^s of the signed_images of `image`)."""
    points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, panels.dimensions)
    density = np.asarray(density, dtype=np.float64).reshape(-1)
    images = signed_images(panels, image)
    potential = np.zeros(points.shape[0])
    field = np.zeros(points.shape)
    rows_per_chunk = max(1, CHUNK_VALUES // max(panels.count, 1))
    for low in range(0, points.shape[0], rows_per_chunk):
        part = slice(low, min(points.shape[0], low + rows_per_chunk))
        _point_block(panels, density, points[part], potential[part], field[part])
        for mirrored, sign in images:
            _point_block(mirrored, sign * density, points[part], potential[part], field[part])
    return potential, field


def log_capacity_radius(panels, images=()) -> float:
    """A length R0 > the logarithmic capacity of the union of the panels and their images (signed_images pairs) (2 x the
    diagonal of their bounding box): the 2D kernel ln(R0 / r) is positive definite on any charge then (capacity <=
    diameter / 2)."""
    corners = np.concatenate([part.corners for part in (panels, *(mirrored for mirrored, _ in images))])
    corners = corners.reshape(-1, panels.dimensions)
    return 2.0 * float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0)))

