"""2D exterior Helmholtz boundary elements (pressure_acoustics_bem): straight panels with constant pressure p and flux
q = dp/dn, midpoint collocation, the Burton-Miller combination of the conventional and the hypersingular boundary
integral equations (no fictitious interior resonances), field evaluation at points; array-module generic (numpy or
cupy: j0 / j1 / y0 / y1 of scipy.special or cupyx.scipy.special, the dense solve by xp.linalg.solve)."""
# Convention exp(+j omega t): outgoing G(r) = -j/4 H0^(2)(k r), (lap + k^2) G = -delta. n is the unit normal out of the
# bodies (into the fluid), R = x - y, r = |R|; for x in the fluid p(x) = p_inc(x) + int (p dG/dn_y - G q) ds_y, and on
# a smooth boundary point (panel midpoints: no corners):
#   CBIE  (1/2 I - D) p + S q = p_inc,         S = int G,  D = int dG/dn_y = (jk/4) H1 (-(R.n_y)/r)
#   HBIE  -H p + (1/2 I + K') q = q_inc,       K' = int dG/dn_x = (jk/4) H1 (R.n_x)/r,
#         H = fp int d2G/dn_x dn_y = (jk^2/4) H2 (R.n_x)(R.n_y)/r^2 - (jk/4) H1 (n_x.n_y)/r
#   Burton-Miller: CBIE + alpha HBIE, alpha = -j / k (the conjugate of the i / k of exp(-i omega t); any Im(alpha) != 0
#   removes the interior resonances; 0 = CBIE alone).
# Panel quadrature: Gauss (FAR_POINTS) per panel; pairs closer than NEAR_FACTOR panel lengths (collocation or field
# point to panel midpoint) take NEAR_SUBPANELS x NEAR_POINTS; the self panel (flat: D = K' = 0) subtracts the Laplace
# parts analytically: int_-a^a G = -(1/pi)(a ln a - a) + 2 int_0^a (G + ln s / (2 pi)), H = fp int 1 / (2 pi s^2) =
# -1 / (pi a) + 2 int_0^a (-(jk/4) H1(ks)/s - 1 / (2 pi s^2)) (log-singular remainders: s = a u^2, Gauss in u).
# Boundary kinds per panel (p = a u + b, q = c u + d for the unknown u): hard (q = 0), soft (p = p0), velocity (q = -j
# omega rho v_n, v_n along n), impedance (q = j omega rho p / Z, Z = p / v_into_the_body).
import math
from dataclasses import dataclass

import numpy as np

from ...fem.elements import edge_geometry

KINDS = ('hard', 'soft', 'velocity', 'impedance')
FAR_POINTS = 6
NEAR_FACTOR = 3.0
NEAR_SUBPANELS = 8
NEAR_POINTS = 8
SELF_POINTS = 16
CHUNK_VALUES = 2_000_000   # complex pair-point values per chunk of an assembly / field evaluation


@dataclass(frozen=True, eq=False)
class Panels:
    """Straight panels of the body outlines (host float64): ends (n, 2), unit normals out of the bodies, lengths, the
    body element of each and its boundary kind index (KINDS) and prescribed value (soft p0, velocity v_n, impedance Z;
    complex)."""
    start: np.ndarray
    end: np.ndarray
    normal: np.ndarray
    length: np.ndarray
    element: np.ndarray
    kind: np.ndarray
    value: np.ndarray

    @property
    def count(self) -> int:
        return int(self.length.size)

    @property
    def midpoint(self) -> np.ndarray:
        return 0.5 * (self.start + self.end)


def outline_panels(mesh, kinds, values, per_edge, geometry_order) -> Panels:
    """Panels of the outline of the body elements (kinds: int per element, -1 fluid; values: complex per element):
    every mesh edge between a body element and a fluid element, cut into per_edge chords of the (curved, geometry
    order 2) edge. ValueError when a body reaches the mesh's outer edge (an open outline) or none exists."""
    kinds = np.asarray(kinds, dtype=np.int64)
    body = kinds >= 0
    pairs = mesh.edge_elements
    first, second = pairs[:, 0], pairs[:, 1]
    outside = second < 0
    open_edges = outside & body[first]
    if open_edges.any():
        raise ValueError(f'{int(open_edges.sum()):,} body edges lie on the outer edge of the mesh: a body must be '
                         'closed inside the window (the fluid around it is unbounded, the window only shows it)')
    second_body = ~outside & body[np.maximum(second, 0)]
    edges = np.flatnonzero(body[first] ^ second_body)
    if not edges.size:
        raise ValueError('no body outline: select the bodies (sound_hard_body, sound_soft_body, vibrating_body, '
                         'impedance_body)')
    element = np.where(body[first[edges]], first[edges], second[edges])
    per_edge = int(per_edge)
    t = np.linspace(0.0, 1.0, per_edge + 1)
    points, _, _ = edge_geometry(mesh, edges, t, geometry_order)          # (k, m + 1, 2)
    start = points[:, :-1].reshape(-1, 2)
    end = points[:, 1:].reshape(-1, 2)
    element = np.repeat(element, per_edge)
    tangent = end - start
    length = np.linalg.norm(tangent, axis=1)
    if not np.all(length > 0.0):
        raise ValueError('a body outline has a panel of zero length')
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]]) / length[:, None]
    toward = mesh.centroids()[element] - 0.5 * (start + end)
    flip = np.sum(toward * normal, axis=1) > 0.0
    normal[flip] = -normal[flip]
    return Panels(start=start, end=end, normal=normal, length=length, element=element, kind=kinds[element],
                  value=np.asarray(values, dtype=np.complex128)[element])


def _special(xp):
    if xp is np:
        from scipy import special
    else:
        from cupyx.scipy import special
    return special.j0, special.j1, special.y0, special.y1


def hankel01(xp, z):
    """(H0^(2)(z), H1^(2)(z)) of real z > 0 (J - j Y)."""
    j0, j1, y0, y1 = _special(xp)
    return j0(z) - 1j * y0(z), j1(z) - 1j * y1(z)


def _rule(xp, points, subpanels=1):
    """(t (q,), w (q,)) of Gauss-Legendre on [0, 1], composite over equal subpanels (host rule moved to xp)."""
    nodes, weights = np.polynomial.legendre.leggauss(int(points))
    t = (0.5 * (nodes + 1.0)[None, :] + np.arange(subpanels)[:, None]) / subpanels
    w = np.broadcast_to(0.5 * weights[None, :] / subpanels, t.shape)
    return xp.asarray(t.ravel()), xp.asarray(np.ascontiguousarray(w).ravel())


def _panel_points(xp, start, end, t):
    """Quadrature points (..., q, 2) along panels (..., 2)."""
    return start[..., None, :] + t[:, None] * (end - start)[..., None, :]


def _kernels(xp, k, x, normal_x, points, normal_y, weights, alpha):
    """Panel sums (S, D, K', H) of the kernels for targets x (..., 2) and panel points (..., q, 2) with weights
    (..., q) (the panel length included); normal_x None: S and D only (field points)."""
    delta = x[..., None, :] - points
    r = xp.sqrt(xp.sum(delta * delta, axis=-1))
    kr = k * r
    h0, h1 = hankel01(xp, kr)
    rn_y = xp.sum(delta * normal_y[..., None, :], axis=-1)
    single = xp.sum(weights * (-0.25j) * h0, axis=-1)
    double = xp.sum(weights * (0.25j * k) * h1 * (-rn_y / r), axis=-1)
    if normal_x is None:
        return single, double
    rn_x = xp.sum(delta * normal_x[..., None, :], axis=-1)
    h2 = 2.0 * h1 / kr - h0
    nn = xp.sum(normal_x * normal_y, axis=-1)[..., None]
    adjoint = xp.sum(weights * (0.25j * k) * h1 * (rn_x / r), axis=-1)
    hyper = xp.sum(weights * ((0.25j * k * k) * h2 * rn_x * rn_y / (r * r) - (0.25j * k) * h1 * nn / r), axis=-1)
    return single, double, adjoint, hyper


def _self_terms(xp, k, half):
    """(S_ii, H_ii) of flat panels of half length `half` (xp float64 (n,)) at their midpoints (module header)."""
    nodes, weights = np.polynomial.legendre.leggauss(SELF_POINTS)
    u = xp.asarray(0.5 * (nodes + 1.0))
    w = xp.asarray(0.5 * weights)
    a = half[:, None]
    s = a * u[None, :]                                    # plain rule: the G remainder is bounded
    h0, _ = hankel01(xp, k * s)
    remainder = (-0.25j) * h0 + xp.log(s) / (2.0 * math.pi)
    single = -(half * xp.log(half) - half) / math.pi + 2.0 * xp.sum(w * a * remainder, axis=-1)
    s = a * (u * u)[None, :]                              # s = a u^2: ds = 2 a u du (log remainder)
    _, h1 = hankel01(xp, k * s)
    remainder = -(0.25j * k) * h1 / s - 1.0 / (2.0 * math.pi * s * s)
    hyper = -1.0 / (math.pi * half) + 2.0 * xp.sum(w * 2.0 * a * u[None, :] * remainder, axis=-1)
    return single, hyper


def boundary_matrices(xp, panels, k, alpha):
    """(A_p, A_q) (n, n) complex on xp: A_p = 1/2 I - D - alpha H, A_q = S + alpha (1/2 I + K') at the panel midpoints
    (module header)."""
    n = panels.count
    start, end = xp.asarray(panels.start), xp.asarray(panels.end)
    normal, length = xp.asarray(panels.normal), xp.asarray(panels.length)
    midpoint = 0.5 * (start + end)
    a_p = xp.empty((n, n), dtype=xp.complex128)
    a_q = xp.empty((n, n), dtype=xp.complex128)
    t, w = _rule(xp, FAR_POINTS)
    t_near, w_near = _rule(xp, NEAR_POINTS, NEAR_SUBPANELS)
    points = _panel_points(xp, start, end, t)                       # (n, q, 2)
    weights = length[:, None] * w[None, :]
    rows = max(1, CHUNK_VALUES // max(n * t.size, 1))
    for low in range(0, n, rows):
        high = min(n, low + rows)
        x = midpoint[low:high, None, :]
        single, double, adjoint, hyper = _kernels(xp, k, x, normal[low:high, None, :], points[None], normal[None],
                                                  weights[None], alpha)
        a_p[low:high] = -double - alpha * hyper
        a_q[low:high] = single + alpha * adjoint
        # near pairs (not the panel itself): the composite rule
        distance = xp.sqrt(xp.sum((midpoint[low:high, None, :] - midpoint[None, :, :]) ** 2, axis=-1))
        near = distance < NEAR_FACTOR * length[None, :]
        index = xp.arange(low, high)
        near[index - low, index] = False
        row, column = xp.nonzero(near)
        if row.size:
            target = row + low
            near_points = _panel_points(xp, start[column], end[column], t_near)
            near_weights = length[column][:, None] * w_near[None, :]
            single, double, adjoint, hyper = _kernels(xp, k, midpoint[target], normal[target], near_points,
                                                      normal[column], near_weights, alpha)
            a_p[target, column] = -double - alpha * hyper
            a_q[target, column] = single + alpha * adjoint
    diagonal = xp.arange(n)
    single, hyper = _self_terms(xp, k, 0.5 * length)
    a_p[diagonal, diagonal] = 0.5 - alpha * hyper
    a_q[diagonal, diagonal] = single + 0.5 * alpha
    return a_p, a_q


def field_values(xp, panels, k, points, pressure, flux):
    """Scattered part sum_j (p_j D_xj - q_j S_xj) at points (m, 2) (xp) of the boundary solution (xp complex (n,))."""
    n = panels.count
    start, end = xp.asarray(panels.start), xp.asarray(panels.end)
    normal, length = xp.asarray(panels.normal), xp.asarray(panels.length)
    midpoint = 0.5 * (start + end)
    t, w = _rule(xp, FAR_POINTS)
    t_near, w_near = _rule(xp, NEAR_POINTS, NEAR_SUBPANELS)
    panel_points = _panel_points(xp, start, end, t)
    weights = length[:, None] * w[None, :]
    points = xp.asarray(points, dtype=xp.float64).reshape(-1, 2)
    values = xp.zeros(points.shape[0], dtype=xp.complex128)
    rows = max(1, CHUNK_VALUES // max(n * t.size, 1))
    for low in range(0, points.shape[0], rows):
        high = min(points.shape[0], low + rows)
        x = points[low:high, None, :]
        distance = xp.sqrt(xp.sum((x - midpoint[None, :, :]) ** 2, axis=-1))
        near = distance < NEAR_FACTOR * length[None, :]
        single, double = _kernels(xp, k, x, None, panel_points[None], normal[None], weights[None], 0.0)
        single = xp.where(near, 0.0, single)
        double = xp.where(near, 0.0, double)
        values[low:high] = double @ pressure - single @ flux
        row, column = xp.nonzero(near)
        if row.size:
            target = row + low
            near_points = _panel_points(xp, start[column], end[column], t_near)
            near_weights = length[column][:, None] * w_near[None, :]
            single, double = _kernels(xp, k, points[target], None, near_points, normal[column], near_weights, 0.0)
            contribution = double * pressure[column] - single * flux[column]
            if xp is np:
                np.add.at(values, target, contribution)
            else:
                import cupyx
                cupyx.scatter_add(values, target, contribution)
    return values


def boundary_coefficients(xp, panels, omega, density):
    """(a, b, c, d) complex (n,) on xp of p = a u + b, q = c u + d per panel kind (module header)."""
    kind = panels.kind
    value = panels.value
    n = panels.count
    a, b, c, d = (np.zeros(n, dtype=np.complex128) for _ in range(4))
    hard, soft, velocity, impedance = (kind == KINDS.index(name) for name in KINDS)
    a[hard | velocity | impedance] = 1.0
    b[soft] = value[soft]
    c[soft] = 1.0
    d[velocity] = -1j * omega * density * value[velocity]
    if np.any(impedance & ~(np.abs(value) > 0.0)):
        raise ValueError('an impedance body needs Z != 0')
    c[impedance] = 1j * omega * density / value[impedance]
    if np.any(kind < 0) or np.any(kind >= len(KINDS)):
        raise ValueError('a panel has no boundary kind')
    return tuple(xp.asarray(array) for array in (a, b, c, d))


def solve_boundary(xp, panels, k, omega, density, incident, incident_flux, alpha):
    """(p, q) complex (n,) on xp at the panels: the Burton-Miller system (A_p diag a + A_q diag c) u = p_inc + alpha
    q_inc - A_p b - A_q d solved densely (xp.linalg.solve)."""
    a_p, a_q = boundary_matrices(xp, panels, k, alpha)
    a, b, c, d = boundary_coefficients(xp, panels, omega, density)
    rhs = xp.asarray(incident) + alpha * xp.asarray(incident_flux) - a_p @ b - a_q @ d
    matrix = a_p * a[None, :] + a_q * c[None, :]
    del a_p, a_q
    unknown = xp.linalg.solve(matrix, rhs)
    return a * unknown + b, c * unknown + d
