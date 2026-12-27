"""3D exterior Helmholtz boundary elements (pressure_acoustics_bem_3d): flat triangular panels with constant pressure p
and flux q = dp/dn, centroid collocation, the Burton-Miller combination of the conventional and the hypersingular
boundary integral equations with analytic Laplace parts for the singular and near-singular integrals, the field at
points and the far-field amplitude; array-module generic (numpy or cupy; the one assembled dense matrix solved by
solvers.dense_lu)."""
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
# Evaluation: influence_rows forms the combined kernels (s D - alpha H, S + alpha K') of (target, panel) blocks through
# pair_sums_kernel (one thread / numba iteration per pair over its quadrature points, no point-sized temporaries): the
# dense block on the far rule, then the near pairs by index list on the composite rule.
# Far field: p_s(r d) -> F(d) exp(-j k r) / r, F(d) = (1 / (4 pi)) int exp(j k d.(y - x0)) (j k (d.n_y) p - q) ds_y
# about the reference point x0 (the area-weighted panel centroid).
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ...core.backend import cp, to_host
from ...core.kernels import raw_twin
from .bem2d import KINDS, boundary_coefficients   # noqa: F401 (KINDS re-exported for the 3D solver)
from .surface3d import lattice

FAR_DEGREE = 4           # Dunavant degree of far pairs (6 points)
NEAR_FACTOR = 2.5        # x the panel's longest edge: pairs closer than this take the analytic Laplace parts
NEAR_LEVEL = 2           # composite rule of the near remainders: 4^NEAR_LEVEL sub-triangles x the far rule
DUFFY_POINTS = 8         # Gauss points per direction of the Duffy self rule (3 x 64 points per panel)
CHUNK_VALUES = 1_000_000  # (target, panel) pairs per chunk of an assembly / field evaluation (far field: pair points)
_HOST_POINTS = 1 << 17   # pair-point values per chunk of the numpy pair sums (no numba)
_BLOCK = 256             # threads per block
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
    bary, weights = np.array(bary, order='C'), np.array(weights)     # writable copies: one numba signature
    lattice_points, triangles = lattice(NEAR_LEVEL)
    sub = lattice_points[triangles]                                  # (s, 3, 3): sub-triangle corner barycentrics
    composite = np.ascontiguousarray(np.einsum('qi,sij->sqj', bary, sub).reshape(-1, 3))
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


# ---- pair kernel: A = double_sign D - alpha H, B = S + alpha K' per (target, panel) pair, the kernel sums over the
# panel's quadrature points (remainder: minus the Laplace parts). listed 0: pair = target x n_panels + panel (the dense
# block); 1: the pairs (row, column). alpha 0: only S, D (target_normals unread). The three twins change together ----
_PAIR_SOURCE = r"""
extern "C" __global__
void bem3d_pair_sums(
    const double* __restrict__ targets, const double* __restrict__ target_normals,
    const double* __restrict__ corners, const double* __restrict__ panel_normals, const double* __restrict__ area,
    const double* __restrict__ bary, const double* __restrict__ weights,
    const long long* __restrict__ row, const long long* __restrict__ column,
    double2* __restrict__ double_part, double2* __restrict__ single_part,
    double k, double alpha_re, double alpha_im, double double_sign,
    int remainder, int listed, int n_panels, int n_points, int count)
{
    const double inverse_four_pi = 0.07957747154594767;
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= count) return;
    const long long i = listed ? row[pair] : (long long)(pair / n_panels);
    const long long j = listed ? column[pair] : (long long)(pair % n_panels);
    const bool full = alpha_re != 0.0 || alpha_im != 0.0;
    const double x[3] = {targets[3 * i], targets[3 * i + 1], targets[3 * i + 2]};
    const double ny[3] = {panel_normals[3 * j], panel_normals[3 * j + 1], panel_normals[3 * j + 2]};
    double nx[3] = {0.0, 0.0, 0.0};
    if (full) for (int a = 0; a < 3; ++a) nx[a] = target_normals[3 * i + a];
    const double nn = nx[0] * ny[0] + nx[1] * ny[1] + nx[2] * ny[2];
    const double* p = corners + 9 * j;
    const double one = remainder ? 1.0 : 0.0;
    double s_re = 0.0, s_im = 0.0, d_re = 0.0, d_im = 0.0, a_re = 0.0, a_im = 0.0, h_re = 0.0, h_im = 0.0;
    for (int q = 0; q < n_points; ++q) {
        const double b0 = bary[3 * q], b1 = bary[3 * q + 1], b2 = bary[3 * q + 2];
        const double rx = x[0] - (b0 * p[0] + b1 * p[3] + b2 * p[6]);
        const double ry = x[1] - (b0 * p[1] + b1 * p[4] + b2 * p[7]);
        const double rz = x[2] - (b0 * p[2] + b1 * p[5] + b2 * p[8]);
        const double r2 = rx * rx + ry * ry + rz * rz;
        const double r = sqrt(r2);
        const double kr = k * r;
        double sine, cosine;
        sincos(kr, &sine, &cosine);
        const double w_single = weights[q] * inverse_four_pi / r;
        const double w_scale = w_single / r2;
        const double rn_y = rx * ny[0] + ry * ny[1] + rz * ny[2];
        const double first_re = cosine + kr * sine - one;       // E (1 + j k r), E = cos - j sin
        const double first_im = kr * cosine - sine;
        s_re += w_single * (cosine - one);
        s_im -= w_single * sine;
        d_re += w_scale * rn_y * first_re;
        d_im += w_scale * rn_y * first_im;
        if (full) {
            const double rn_x = rx * nx[0] + ry * nx[1] + rz * nx[2];
            const double even = 3.0 - kr * kr, odd = 3.0 * kr;  // E (3 + 3 j k r - k^2 r^2)
            const double third_re = even * cosine + odd * sine - 3.0 * one;
            const double third_im = odd * cosine - even * sine;
            const double both = rn_x * rn_y / r2;
            a_re -= w_scale * rn_x * first_re;
            a_im -= w_scale * rn_x * first_im;
            h_re += w_scale * (first_re * nn - third_re * both);
            h_im += w_scale * (first_im * nn - third_im * both);
        }
    }
    const double panel_area = area[j];
    double_part[pair].x = panel_area * (double_sign * d_re - (alpha_re * h_re - alpha_im * h_im));
    double_part[pair].y = panel_area * (double_sign * d_im - (alpha_re * h_im + alpha_im * h_re));
    single_part[pair].x = panel_area * (s_re + alpha_re * a_re - alpha_im * a_im);
    single_part[pair].y = panel_area * (s_im + alpha_re * a_im + alpha_im * a_re);
}
"""


def _pair_sums_host(targets, target_normals, corners, panel_normals, area, bary, weights, row, column, double_part,
                    single_part, k, alpha_re, alpha_im, double_sign, remainder, listed, n_panels, n_points, count):
    alpha = complex(alpha_re, alpha_im)
    field = alpha == 0.0
    count, n_panels = int(count), int(n_panels)
    rows = max(1, _HOST_POINTS // int(n_points))
    for low in range(0, count, rows):
        part = slice(low, min(count, low + rows))
        if listed:
            i, j = row[part], column[part]
        else:
            pair = np.arange(part.start, part.stop)
            i, j = pair // n_panels, pair % n_panels
        sums = _kernel_sums(np, float(k), targets[i], None if field else target_normals[i],
                            _map_points(bary, corners[j]), panel_normals[j], area[j, None] * weights[None, :],
                            bool(remainder), field=field)
        double_part[part] = double_sign * sums[1] if field else double_sign * sums[1] - alpha * sums[3]
        single_part[part] = sums[0] if field else sums[0] + alpha * sums[2]


def _pair_sums_numba(numba):
    """numba twin of the pair sums: the CUDA loop in real arithmetic, parallel over the pairs."""
    @numba.njit(parallel=True, cache=True, error_model='numpy')
    def bem3d_pair_sums(targets, target_normals, corners, panel_normals, area, bary, weights, row, column, double_part,
                        single_part, k, alpha_re, alpha_im, double_sign, remainder, listed, n_panels, n_points, count):
        full = alpha_re != 0.0 or alpha_im != 0.0
        one = 1.0 if remainder != 0 else 0.0
        for prange_pair in numba.prange(count):
            pair = np.int64(prange_pair)   # uint64 in the parfor: mixed with int64 -> float64
            if listed != 0:
                i, j = row[pair], column[pair]
            else:
                i, j = pair // n_panels, pair % n_panels
            x0, x1, x2 = targets[i, 0], targets[i, 1], targets[i, 2]
            ny0, ny1, ny2 = panel_normals[j, 0], panel_normals[j, 1], panel_normals[j, 2]
            nx0, nx1, nx2 = 0.0, 0.0, 0.0
            if full:
                nx0, nx1, nx2 = target_normals[i, 0], target_normals[i, 1], target_normals[i, 2]
            nn = nx0 * ny0 + nx1 * ny1 + nx2 * ny2
            s_re, s_im, d_re, d_im = 0.0, 0.0, 0.0, 0.0
            a_re, a_im, h_re, h_im = 0.0, 0.0, 0.0, 0.0
            for q in range(n_points):
                b0, b1, b2 = bary[q, 0], bary[q, 1], bary[q, 2]
                rx = x0 - (b0 * corners[j, 0, 0] + b1 * corners[j, 1, 0] + b2 * corners[j, 2, 0])
                ry = x1 - (b0 * corners[j, 0, 1] + b1 * corners[j, 1, 1] + b2 * corners[j, 2, 1])
                rz = x2 - (b0 * corners[j, 0, 2] + b1 * corners[j, 1, 2] + b2 * corners[j, 2, 2])
                r2 = rx * rx + ry * ry + rz * rz
                r = math.sqrt(r2)
                kr = k * r
                sine, cosine = math.sin(kr), math.cos(kr)
                w_single = weights[q] / (_FOUR_PI * r)
                w_scale = w_single / r2
                rn_y = rx * ny0 + ry * ny1 + rz * ny2
                first_re = cosine + kr * sine - one
                first_im = kr * cosine - sine
                s_re += w_single * (cosine - one)
                s_im -= w_single * sine
                d_re += w_scale * rn_y * first_re
                d_im += w_scale * rn_y * first_im
                if full:
                    rn_x = rx * nx0 + ry * nx1 + rz * nx2
                    even, odd = 3.0 - kr * kr, 3.0 * kr
                    third_re = even * cosine + odd * sine - 3.0 * one
                    third_im = odd * cosine - even * sine
                    both = rn_x * rn_y / r2
                    a_re -= w_scale * rn_x * first_re
                    a_im -= w_scale * rn_x * first_im
                    h_re += w_scale * (first_re * nn - third_re * both)
                    h_im += w_scale * (first_im * nn - third_im * both)
            panel_area = area[j]
            double_part[pair] = complex(panel_area * (double_sign * d_re - (alpha_re * h_re - alpha_im * h_im)),
                                        panel_area * (double_sign * d_im - (alpha_re * h_im + alpha_im * h_re)))
            single_part[pair] = complex(panel_area * (s_re + alpha_re * a_re - alpha_im * a_im),
                                        panel_area * (s_im + alpha_re * a_im + alpha_im * a_re))
    return bem3d_pair_sums


pair_sums_kernel = raw_twin('acoustics.bem3d_pair_sums', cp.RawKernel(_PAIR_SOURCE, 'bem3d_pair_sums'),
                            _pair_sums_host, numba=_pair_sums_numba)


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


@dataclass(frozen=True, eq=False)
class PanelArrays:
    """The Panels3D geometry on the xp, C-contiguous float64 (read by pair_sums_kernel)."""
    corners: object
    normal: object
    area: object
    centroid: object
    diameter: object


def panel_arrays(xp, panels) -> PanelArrays:
    return PanelArrays(*(xp.asarray(np.ascontiguousarray(values)) for values in (
        panels.corners, panels.normal, panels.area, panels.centroid, panels.diameter)))


def pair_sums(xp, k, x, normal_x, geometry, rule, alpha, double_sign, *, pairs=None) -> tuple:
    """(double_sign D - alpha H, S + alpha K') complex, flat, of every (target, panel) pair on `rule` (barycentrics,
    weights); pairs (row, column): those pairs only, minus the Laplace parts."""
    n_panels = int(geometry.area.size)
    count = int(x.shape[0]) * n_panels if pairs is None else int(pairs[0].size)
    double_part = xp.empty(count, dtype=xp.complex128)
    single_part = xp.empty(count, dtype=xp.complex128)
    row, column = (xp.zeros(1, dtype=xp.int64),) * 2 if pairs is None else pairs
    alpha = complex(alpha)
    bary, weights = rule
    listed = np.int32(pairs is not None)
    pair_sums_kernel(((count + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
        x, x if normal_x is None else normal_x, geometry.corners, geometry.normal, geometry.area, bary, weights, row,
        column, double_part, single_part, np.float64(k), np.float64(alpha.real), np.float64(alpha.imag),
        np.float64(double_sign), listed, listed, np.int32(n_panels), np.int32(weights.size), np.int32(count)))
    return double_part, single_part


def _near_parts(xp, k, x, normal_x, geometry, rules, alpha, double_sign, row, column) -> tuple:
    """(double_sign D - alpha H, S + alpha K') complex (pairs,) of the near (target, panel) pairs row, column (int64,
    C-contiguous): the analytic Laplace parts plus the remainders on the composite rule."""
    field = complex(alpha) == 0.0
    laplace = _laplace_parts(xp, x[row], None if field else normal_x[row], geometry.corners[column],
                             geometry.normal[column], field=field)
    double_rest, single_rest = pair_sums(xp, k, x, normal_x, geometry, rules[2:4], alpha, double_sign,
                                         pairs=(row, column))
    return (double_rest + (double_sign * laplace[1] if field else double_sign * laplace[1] - alpha * laplace[3]),
            single_rest + (laplace[0] if field else laplace[0] + alpha * laplace[2]))


def influence_rows(xp, k, x, normal_x, geometry, rules, alpha, double_sign, *, first_panel=None) -> tuple:
    """(double_sign D - alpha H, S + alpha K') complex (m, n) of C-contiguous targets x (m, 3) with normals normal_x
    (None with alpha 0): far rule, near pairs by analytic Laplace parts + composite remainders. first_panel: the targets
    are the centroids of panels first_panel.. (their self entries are the caller's)."""
    double_part, single_part = pair_sums(xp, k, x, normal_x, geometry, rules[:2], alpha, double_sign)
    near = _near_pairs(xp, x, geometry.centroid, geometry.diameter)
    if first_panel is not None:
        local = xp.arange(x.shape[0])
        near[local, local + first_panel] = False
    row, column = (xp.ascontiguousarray(index) for index in xp.nonzero(near))   # numpy returns strided views
    if row.size:
        flat = row * near.shape[1] + column
        double_part[flat], single_part[flat] = _near_parts(xp, k, x, normal_x, geometry, rules, alpha, double_sign, row,
                                                           column)
    return double_part.reshape(near.shape), single_part.reshape(near.shape)


def boundary_system(xp, panels, k, omega, density, incident, incident_flux, alpha) -> tuple:
    """(matrix (n, n), rhs (n,), (a, b, c, d)) complex128 on xp at the panel centroids: the Burton-Miller system
    (A_p diag a + A_q diag c) u = p_inc + alpha q_inc - A_p b - A_q d (bem2d.boundary_coefficients), A_p = 1/2 I - D -
    alpha H, A_q = S + alpha (1/2 I + K'), assembled per row chunk straight into the one C-contiguous dense matrix."""
    n = panels.count
    rules = _rules(xp)
    geometry = panel_arrays(xp, panels)
    a, b, c, d = boundary_coefficients(xp, panels, omega, density)
    self_single, self_hyper = self_terms(xp, panels, k, rules)
    matrix = xp.empty((n, n), dtype=xp.complex128)
    rhs = xp.asarray(incident, dtype=xp.complex128) + alpha * xp.asarray(incident_flux, dtype=xp.complex128)
    rows = max(1, CHUNK_VALUES // max(n, 1))
    for low in range(0, n, rows):
        high = min(n, low + rows)
        block_p, block_q = influence_rows(xp, k, geometry.centroid[low:high], geometry.normal[low:high], geometry,
                                          rules, alpha, -1.0, first_panel=low)
        local = xp.arange(high - low)
        block_p[local, local + low] = 0.5 - alpha * self_hyper[low:high]          # D_ii = K'_ii = 0
        block_q[local, local + low] = self_single[low:high] + 0.5 * alpha
        rhs[low:high] -= block_p @ b + block_q @ d
        matrix[low:high] = block_p * a[None, :] + block_q * c[None, :]
        del block_p, block_q
    return matrix, rhs, (a, b, c, d)


def boundary_solution(coefficients, unknown) -> tuple:
    """(p, q) (n,) at the panel centroids from the solution of boundary_system."""
    a, b, c, d = coefficients
    return a * unknown + b, c * unknown + d


def field_values(xp, panels, k, points, pressure, flux):
    """Scattered part sum_j (p_j D_xj - q_j S_xj) at points (m, 3) of the boundary solution (xp complex (n,))."""
    rules = _rules(xp)
    geometry = panel_arrays(xp, panels)
    points = xp.asarray(np.ascontiguousarray(to_host(points), dtype=np.float64).reshape(-1, 3))
    values = xp.zeros(points.shape[0], dtype=xp.complex128)
    rows = max(1, CHUNK_VALUES // max(panels.count, 1))
    for low in range(0, points.shape[0], rows):
        part = slice(low, min(points.shape[0], low + rows))
        double, single = influence_rows(xp, k, points[part], None, geometry, rules, 0.0, 1.0)
        values[part] = double @ pressure - single @ flux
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
