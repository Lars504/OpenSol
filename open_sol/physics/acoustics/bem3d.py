"""3D exterior Helmholtz boundary elements (pressure_acoustics_bem_3d): flat triangular panels with constant pressure p
and flux q = dp/dn, centroid collocation, the Burton-Miller combination of the conventional and the hypersingular
boundary integral equations with analytic Laplace parts for the singular and near-singular integrals, the field at
points and the far-field amplitude; array-module generic (numpy or cupy; the dense LU by scipy.linalg or
cupyx.scipy.linalg, overwriting the one assembled matrix)."""
# Convention exp(+j omega t): G(r) = exp(-j k r) / (4 pi r), (lap + k^2) G = -delta. n is the unit normal out of the
# bodies (into the fluid), R = x - y, r = |R|, E = exp(-j k r). For x in the fluid p(x) = p_inc(x) + int (p dG/dn_y -
# G q) ds_y; at a smooth boundary point (panel centroids) the 2D bem2d equations hold unchanged:
#   CBIE  (1/2 I - D) p + S q = p_inc,   HBIE  -H p + (1/2 I + K') q = q_inc,   Burton-Miller CBIE + alpha HBIE,
#   alpha = -j / k (bem2d header), with the kernels
#   S = G,  D = G (1 + j k r) (R.n_y) / r^2,  K' = -G (1 + j k r) (R.n_x) / r^2,
#   H = G / r^2 [-(3 + 3 j k r - k^2 r^2) (R.n_x)(R.n_y) / r^2 + (1 + j k r) (n_x.n_y)].
# Quadrature: far pairs (collocation / field point beyond NEAR_FACTOR x the panel's longest edge from its centroid) a
# FAR_DEGREE Dunavant rule per panel. Near pairs and the self panel split every kernel into its Laplace part (k = 0)
# and a remainder: the Laplace parts of a flat triangle are analytic for any point off its edges (_laplace_parts:
#   int 1/r = sum_e h_e L_e - |w| sum_e beta_e (Wilton et al. 1984), L_e = ln((R+ + s+) / (R- + s-)) per edge,
#   int R/r^3 = sum_e m_e L_e + n Omega_w (m_e the outward in-plane edge normal, Omega_w = int w / r^3 the signed solid
#   angle, van Oosterom-Strackee), grad_x Omega_w = -sum_e V_e with V_e = (a x b)(|a| + |b|) / (|a||b|(|a||b| + a.b))
#   (a, b = the edge ends - x: the Biot-Savart line integral), so H_0 = -(n_x . sum_e V_e) / (4 pi);
#   at a point inside the panel's plane this is the Hadamard finite part -(1/(4 pi)) loop dtheta / rho(theta), the
#   constant-panel collocation treatment of the hypersingular self term; D_ii = K'_ii = 0 on the flat panel);
# the remainders (S - S_0 ~ -j k / (4 pi), H - H_0 ~ k^2 / (8 pi r)) take a composite rule of NEAR_LEVEL subdivisions
# on near panels and a Duffy rule (the panel split at the collocation point into three triangles, DUFFY_POINTS^2 Gauss
# points each, Jacobian ~ the distance) on the self panel.
# Far field: p_s(r d) -> F(d) exp(-j k r) / r, F(d) = (1 / (4 pi)) int exp(j k d.(y - x0)) (j k (d.n_y) p - q) ds_y
# about the reference point x0 (the area-weighted panel centroid).
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .bem2d import KINDS, boundary_coefficients   # noqa: F401 (KINDS re-exported for the 3D solver)
from .surface3d import lattice

FAR_DEGREE = 4           # Dunavant degree of far pairs (6 points)
NEAR_FACTOR = 2.5        # x the panel's longest edge: pairs closer than this take the analytic Laplace parts
NEAR_LEVEL = 2           # composite rule of the near remainders: 4^NEAR_LEVEL sub-triangles x the far rule
DUFFY_POINTS = 8         # Gauss points per direction of the Duffy self rule (3 x 64 points per panel)
CHUNK_VALUES = 1_000_000  # complex pair-point values per chunk of an assembly / field evaluation
_FOUR_PI = 4.0 * math.pi


@dataclass(frozen=True, eq=False)
class Panels3D:
    """Flat triangular panels of the body surfaces (host float64): corners (n, 3, 3) counter-clockwise about the unit
    normals out of the bodies, areas, centroids, longest edges, the body element of each and its boundary kind index
    (bem2d.KINDS) and prescribed value (soft p0, velocity v_n, impedance Z; complex)."""
    corners: np.ndarray
    normal: np.ndarray
    area: np.ndarray
    centroid: np.ndarray
    diameter: np.ndarray
    element: np.ndarray
    kind: np.ndarray
    value: np.ndarray

    @property
    def count(self) -> int:
        return int(self.area.size)

    @property
    def reference_point(self) -> np.ndarray:
        """(3,) area-weighted centroid of the panels: the far-field phase reference x0."""
        return (self.area[:, None] * self.centroid).sum(axis=0) / self.area.sum()


def panels_from_surface(surface, element, kinds, values) -> Panels3D:
    """Panels3D of surface3d.SurfaceTriangles whose parent faces have body elements `element` (int per face row):
    kind / value per element (kinds int per element, -1 fluid; values complex per element)."""
    owner = np.asarray(element, dtype=np.int64)[surface.face_row]
    kinds = np.asarray(kinds, dtype=np.int64)
    if np.any(kinds[owner] < 0):
        raise ValueError('a panel has no body element')
    return Panels3D(corners=surface.corners, normal=surface.normal, area=surface.area, centroid=surface.centroid,
                    diameter=surface.diameter, element=owner, kind=kinds[owner],
                    value=np.asarray(values, dtype=np.complex128)[owner])


@lru_cache(maxsize=None)
def _host_rules() -> tuple:
    """Host (far barycentric (q, 3), far weights (q,), composite barycentric (Q, 3), composite weights (Q,), Duffy
    (u (D,), v (D,), w (D,)) on [0, 1]^2), weights summing to 1 (far, composite) / to the unit square area (Duffy)."""
    from ...fem.quadrature3d import triangle_face_rule
    bary, weights = triangle_face_rule(FAR_DEGREE)
    lattice_points, triangles = lattice(NEAR_LEVEL)
    sub = lattice_points[triangles]                                  # (s, 3, 3): sub-triangle corner barycentrics
    composite = np.einsum('qi,sij->sqj', bary, sub).reshape(-1, 3)
    composite_weights = np.tile(weights / triangles.shape[0], triangles.shape[0])
    nodes, gauss = np.polynomial.legendre.leggauss(DUFFY_POINTS)
    nodes, gauss = 0.5 * (nodes + 1.0), 0.5 * gauss
    u, v = np.meshgrid(nodes, nodes, indexing='ij')
    w = np.outer(gauss, gauss)
    return (np.asarray(bary), np.asarray(weights), composite, composite_weights,
            (u.ravel(), v.ravel(), w.ravel()))


def _rules(xp) -> tuple:
    bary, weights, composite, composite_weights, duffy = _host_rules()
    return (xp.asarray(bary), xp.asarray(weights), xp.asarray(composite), xp.asarray(composite_weights),
            tuple(xp.asarray(array) for array in duffy))


def _map_points(bary, corners):
    """(..., q, 3) points of barycentrics (q, 3) on triangles (..., 3, 3)."""
    return (bary[:, 0, None] * corners[..., None, 0, :] + bary[:, 1, None] * corners[..., None, 1, :]
            + bary[:, 2, None] * corners[..., None, 2, :])


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _cross(xp, a, b):
    return xp.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def _kernel_sums(xp, k, x, normal_x, points, normal_y, weights, remainder, field=False):
    """Weighted sums over the last axis of (S, D, K', H) (field: (S, D)) for targets x (..., 3) and points (..., q, 3)
    with weights (..., q) (areas included); normal_x (..., 3), normal_y (..., 3) broadcast against the pairs;
    remainder: minus the Laplace parts (module header)."""
    delta = x[..., None, :] - points
    r2 = _dot(delta, delta)
    r = xp.sqrt(r2)
    kr = k * r
    phase = xp.exp(-1j * kr)
    inv = 1.0 / (_FOUR_PI * r)
    rn_y = _dot(delta, normal_y[..., None, :])
    first = phase * (1.0 + 1j * kr)                       # E (1 + j k r)
    if remainder:
        single = (phase - 1.0) * inv
        first = first - 1.0
    else:
        single = phase * inv
    scale = inv / r2                                       # 1 / (4 pi r^3)
    sums = [xp.sum(weights * single, axis=-1), xp.sum(weights * (first * scale * rn_y), axis=-1)]
    if field:
        return sums
    rn_x = _dot(delta, normal_x[..., None, :])
    nn = _dot(normal_x, normal_y)[..., None]
    third = phase * (3.0 + 3j * kr - kr * kr)
    if remainder:
        third = third - 3.0
    sums.append(xp.sum(weights * (-first * scale * rn_x), axis=-1))
    sums.append(xp.sum(weights * (scale * (first * nn - third * rn_x * rn_y / r2)), axis=-1))
    return sums


def _laplace_parts(xp, x, normal_x, corners, normal_y, field=False):
    """(S_0, D_0, K'_0, H_0) (field: (S_0, D_0)) of k = 0 over flat triangles corners (p, 3, 3) counter-clockwise
    about normal_y (p, 3) for points x (p, 3) off their edges (module header); real float64 (p,)."""
    w = _dot(x - corners[:, 0], normal_y)
    abs_w = xp.abs(w)
    single = xp.zeros(x.shape[0], dtype=xp.float64)
    beta = xp.zeros_like(single)
    in_plane = xp.zeros_like(x)
    bound = xp.zeros_like(x)
    lengths = [xp.sqrt(_dot(corners[:, edge] - x, corners[:, edge] - x)) for edge in range(3)]
    for edge in range(3):
        a = corners[:, edge] - x
        b = corners[:, (edge + 1) % 3] - x
        side = b - a
        tangent = side / xp.sqrt(_dot(side, side))[:, None]
        outward = _cross(xp, tangent, normal_y)
        length_a, length_b = lengths[edge], lengths[(edge + 1) % 3]
        s_minus, s_plus = _dot(a, tangent), _dot(b, tangent)
        height = _dot(a, outward)                          # in-plane distance, positive inside
        rho2 = height * height + w * w
        forward = (s_plus + s_minus) > 0.0
        numerator = xp.where(forward, length_b + s_plus, length_a - s_minus)
        denominator = xp.where(forward, length_a + s_minus, length_b - s_plus)
        log_term = xp.log(xp.maximum(numerator, 1e-300) / xp.maximum(denominator, 1e-300))
        single += height * log_term
        beta += (xp.arctan2(height * s_plus, rho2 + abs_w * length_b)
                 - xp.arctan2(height * s_minus, rho2 + abs_w * length_a))
        in_plane += outward * log_term[:, None]
        if not field:
            product = length_a * length_b
            loop = product * (product + _dot(a, b))
            bound += _cross(xp, a, b) * ((length_a + length_b) / xp.where(loop > 0.0, loop, 1.0))[:, None]
    single = (single - abs_w * beta) / _FOUR_PI
    a0, a1, a2 = (corners[:, index] - x for index in range(3))
    triple = _dot(a0, _cross(xp, a1, a2))
    denominator = (lengths[0] * lengths[1] * lengths[2] + _dot(a0, a1) * lengths[2] + _dot(a0, a2) * lengths[1]
                   + _dot(a1, a2) * lengths[0])
    omega = -2.0 * xp.arctan2(triple, denominator)          # int w / r^3, signed like w
    double = omega / _FOUR_PI
    if field:
        return single, double
    gradient = in_plane + normal_y * omega[:, None]        # int R / r^3
    adjoint = -_dot(normal_x, gradient) / _FOUR_PI
    hyper = -_dot(normal_x, bound) / _FOUR_PI
    return single, double, adjoint, hyper


def _duffy_points(xp, corners, centroid, duffy):
    """(points (n, 3 D, 3), weights (n, 3 D)) of the Duffy rule of panels at their centroids (module header)."""
    u, v, w = duffy
    points, weights = [], []
    for edge in range(3):
        start = corners[:, edge]
        end = corners[:, (edge + 1) % 3]
        first = start - centroid
        side = end - start
        double_area = xp.sqrt(_dot(_cross(xp, first, side), _cross(xp, first, side)))
        points.append(centroid[:, None, :] + u[None, :, None] * first[:, None, :]
                      + (u * v)[None, :, None] * side[:, None, :])
        weights.append(double_area[:, None] * (w * u)[None, :])
    return xp.concatenate(points, axis=1), xp.concatenate(weights, axis=1)


def self_terms(xp, panels, k, rules=None):
    """(S_ii, H_ii) complex (n,) on xp of the flat panels at their centroids (D_ii = K'_ii = 0)."""
    rules = _rules(xp) if rules is None else rules
    corners = xp.asarray(panels.corners)
    centroid = xp.asarray(panels.centroid)
    normal = xp.asarray(panels.normal)
    single0, _, _, hyper0 = _laplace_parts(xp, centroid, normal, corners, normal)
    points, weights = _duffy_points(xp, corners, centroid, rules[4])
    delta = centroid[:, None, :] - points
    r = xp.sqrt(_dot(delta, delta))
    kr = k * r
    phase = xp.exp(-1j * kr)
    single = single0 + xp.sum(weights * (phase - 1.0) / (_FOUR_PI * r), axis=1)
    hyper = hyper0 + xp.sum(weights * (phase * (1.0 + 1j * kr) - 1.0) / (_FOUR_PI * r * r * r), axis=1)
    return single, hyper


def _near_pairs(xp, targets, centroid, diameter):
    """Bool (m, n) of targets (m, 3) within NEAR_FACTOR x diameter of panel centroids."""
    offset = targets[:, None, :] - centroid[None, :, :]
    return _dot(offset, offset) < (NEAR_FACTOR * diameter[None, :]) ** 2


def _near_sums(xp, k, x, normal_x, corners, normal_y, area, rules, field=False):
    """Kernel sums of near pairs (x (p, 3), panels corners / normals / areas (p, ...)): analytic Laplace parts plus
    the composite-rule remainders, chunked by CHUNK_VALUES."""
    composite, composite_weights = rules[2], rules[3]
    count = x.shape[0]
    results = [xp.zeros(count, dtype=xp.complex128) for _ in range(2 if field else 4)]
    rows = max(1, CHUNK_VALUES // max(int(composite.shape[0]), 1))
    for low in range(0, count, rows):
        high = min(count, low + rows)
        part = slice(low, high)
        laplace = _laplace_parts(xp, x[part], None if field else normal_x[part], corners[part], normal_y[part],
                                 field=field)
        points = _map_points(composite, corners[part])
        weights = area[part, None] * composite_weights[None, :]
        remainder = _kernel_sums(xp, k, x[part], None if field else normal_x[part], points, normal_y[part], weights,
                                 True, field=field)
        for result, exact, rest in zip(results, laplace, remainder):
            result[part] = exact + rest
    return results


def dense_solve(xp, matrix, rhs):
    """Solution of matrix x = rhs (C-ordered square) by LU, overwriting matrix (scipy.linalg / cupyx.scipy.linalg):
    the factor of matrix.T (a Fortran-ordered view, so LAPACK needs no copy) solved with trans=1."""
    if xp is np:
        from scipy.linalg import lu_factor, lu_solve
    else:
        from cupyx.scipy.linalg import lu_factor, lu_solve
    factor = lu_factor(matrix.T, overwrite_a=True, check_finite=False)
    return lu_solve(factor, rhs, trans=1, overwrite_b=False, check_finite=False)


def solve_boundary(xp, panels, k, omega, density, incident, incident_flux, alpha):
    """(p, q) complex (n,) on xp at the panel centroids: the Burton-Miller system (A_p diag a + A_q diag c) u = p_inc +
    alpha q_inc - A_p b - A_q d (bem2d.boundary_coefficients), A_p = 1/2 I - D - alpha H, A_q = S + alpha (1/2 I + K'),
    assembled per row chunk straight into the one dense matrix and solved by dense_solve."""
    n = panels.count
    rules = _rules(xp)
    far_bary, far_weights = rules[0], rules[1]
    corners = xp.asarray(panels.corners)
    normal = xp.asarray(panels.normal)
    centroid = xp.asarray(panels.centroid)
    area = xp.asarray(panels.area)
    diameter = xp.asarray(panels.diameter)
    a, b, c, d = boundary_coefficients(xp, panels, omega, density)
    points = _map_points(far_bary, corners)                                  # (n, q, 3)
    weights = area[:, None] * far_weights[None, :]
    self_single, self_hyper = self_terms(xp, panels, k, rules)
    matrix = xp.empty((n, n), dtype=xp.complex128)
    rhs = xp.asarray(incident, dtype=xp.complex128) + alpha * xp.asarray(incident_flux, dtype=xp.complex128)
    rows = max(1, CHUNK_VALUES // max(n * int(far_bary.shape[0]), 1))
    for low in range(0, n, rows):
        high = min(n, low + rows)
        x = centroid[low:high]
        single, double, adjoint, hyper = _kernel_sums(xp, k, x[:, None, :], normal[low:high, None, :], points[None],
                                                      normal[None], weights[None], False)
        near = _near_pairs(xp, x, centroid, diameter)
        local = xp.arange(high - low)
        near[local, local + low] = False
        row, column = xp.nonzero(near)
        if row.size:
            values = _near_sums(xp, k, x[row], normal[low + row], corners[column], normal[column], area[column], rules)
            for target, value in zip((single, double, adjoint, hyper), values):
                target[row, column] = value
        single[local, local + low] = self_single[low:high]
        double[local, local + low] = 0.0
        adjoint[local, local + low] = 0.0
        hyper[local, local + low] = self_hyper[low:high]
        block_p = -double - alpha * hyper
        block_q = single + alpha * adjoint
        del single, double, adjoint, hyper
        block_p[local, local + low] += 0.5
        block_q[local, local + low] += 0.5 * alpha
        rhs[low:high] -= block_p @ b + block_q @ d
        matrix[low:high] = block_p * a[None, :] + block_q * c[None, :]
        del block_p, block_q
    unknown = dense_solve(xp, matrix, rhs)
    del matrix
    return a * unknown + b, c * unknown + d


def field_values(xp, panels, k, points, pressure, flux):
    """Scattered part sum_j (p_j D_xj - q_j S_xj) at points (m, 3) of the boundary solution (xp complex (n,))."""
    n = panels.count
    rules = _rules(xp)
    far_bary, far_weights = rules[0], rules[1]
    corners = xp.asarray(panels.corners)
    normal = xp.asarray(panels.normal)
    centroid = xp.asarray(panels.centroid)
    area = xp.asarray(panels.area)
    diameter = xp.asarray(panels.diameter)
    panel_points = _map_points(far_bary, corners)
    weights = area[:, None] * far_weights[None, :]
    points = xp.asarray(points, dtype=xp.float64).reshape(-1, 3)
    values = xp.zeros(points.shape[0], dtype=xp.complex128)
    rows = max(1, CHUNK_VALUES // max(n * int(far_bary.shape[0]), 1))
    for low in range(0, points.shape[0], rows):
        high = min(points.shape[0], low + rows)
        x = points[low:high]
        single, double = _kernel_sums(xp, k, x[:, None, :], None, panel_points[None], normal[None], weights[None],
                                      False, field=True)
        near = _near_pairs(xp, x, centroid, diameter)
        row, column = xp.nonzero(near)
        if row.size:
            near_single, near_double = _near_sums(xp, k, x[row], None, corners[column], normal[column], area[column],
                                                  rules, field=True)
            single[row, column] = near_single
            double[row, column] = near_double
        values[low:high] = double @ pressure - single @ flux
    return values


def far_field(xp, panels, k, directions, pressure, flux):
    """F(d) complex (m,) on xp for unit directions (m, 3) about panels.reference_point (module header) [Pa m]."""
    n = panels.count
    rules = _rules(xp)
    far_bary, far_weights = rules[0], rules[1]
    corners = xp.asarray(panels.corners)
    normal = xp.asarray(panels.normal)
    points = _map_points(far_bary, corners) - xp.asarray(panels.reference_point)   # (n, q, 3)
    weights = xp.asarray(panels.area)[:, None] * far_weights[None, :]
    directions = xp.asarray(directions, dtype=xp.float64).reshape(-1, 3)
    values = xp.zeros(directions.shape[0], dtype=xp.complex128)
    rows = max(1, CHUNK_VALUES // max(n * int(far_bary.shape[0]), 1))
    for low in range(0, directions.shape[0], rows):
        high = min(directions.shape[0], low + rows)
        d = directions[low:high]
        phase = xp.exp(1j * k * (d[:, 0, None, None] * points[None, :, :, 0]
                                 + d[:, 1, None, None] * points[None, :, :, 1]
                                 + d[:, 2, None, None] * points[None, :, :, 2]))           # (m, n, q)
        moment = xp.sum(weights[None] * phase, axis=-1)                                  # (m, n)
        normal_part = d @ normal.T                                                       # (m, n)
        values[low:high] = (moment * (1j * k * normal_part)) @ pressure - moment @ flux
    return values / _FOUR_PI
