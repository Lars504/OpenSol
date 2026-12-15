"""Plate ports of the membrane: numeric strip modes of a straight tensioned Kirchhoff plate guide from the 1D
Hermite strip (fem.line_fem) with per-element coefficients, the exact Dirichlet-to-Neumann map of that semi-discrete
strip (reciprocity-symmetric), the incident load and the modal port powers (guide_modes.StripPortTerms). Host numpy,
scipy inside functions."""
# exp(+j omega t); d = outward distance beyond the port face (the FE normal n), s = the coordinate along it, the guide
# outside straight and invariant in d with the port cut's media per strip element (= port edge, its window element):
# T_nn, T_ss (1 + j eta), rho_s, D (1 + j eta), nu. Strip: Hermite cubic w(s) on the port's edge nodes, walls by kind
# ('clamped' w = 0 and w' = 0 by Nitsche as the 2D clamped edges (K0 += D_wall wall_nitsche), 'supported' w = 0,
# 'symmetry' w' = 0, 'free' nothing; a section end inside the membrane edge is 'clamped'). Writing w(d, s) = sum_i W_i(d)
# N_i(s), the plate energy over the exterior is int W''^T K2 V'' + W'^T K1 V' + W^T K0 V dd + boundary terms with
#   K2 = int D N N,  K1 = int T_nn N N + 2 (1 - nu) D N' N' - (C + C^T),  K0 = int D N'' N'' + T_ss N' N' - rho_s omega^2 N N
# (C_ij = int nu D N_i N_j'', per element; for held walls K1 = T_nn M + 2 D S). Modes W = phi exp(-j beta d), lambda =
# beta^2: (K0 + lambda K1 + lambda^2 K2) phi = 0, 2 n roots (n free strip dofs; D > 0 in every element: K2
# nonsingular), solved densely through the companion pencil per frequency; outgoing branch guide_modes.outgoing_beta (a
# real beta at a real omega takes the sign of positive power flux); numbered by cut-off = Re lambda descending
# (propagating modes first). The exterior boundary form at d = 0 is b(W, V) = sum_k a_k [r_k^w V + r_k^t V'] with
#   r_k^w = j beta_k phi_k^T (lambda_k K2 + K1 + C),  r_k^t = phi_k^T (lambda_k K2 - C^T)
# (V, V' = the traces v and dv/dn of the test function). The traces of mode k are t_k = (phi_k, -j beta_k phi_k), so
# with all 2 n modes the amplitudes of a trace pair t are a = Phi^-1 t and the DtN term added to the operator is
# t(v)^T Z t(w), Z = R^T Phi^-1 (R rows r_k = (r_k^w, r_k^t)). The QEP orthogonality phi_k^T (K1 + (lambda_k + lambda_l)
# K2) phi_l = 0 makes R Phi symmetric (reciprocity), so Z is complex symmetric (kept so by symmetrising round-off).
# FE traces enter through the L2 projection Pi onto the free strip space (w trace and one-sided dn w of the port
# elements; real), so the block on the port elements' P2 dofs is Pi^T Z Pi. An incident mode m of amplitude A (traces
# t_m^- = (phi_m, +j beta_m phi_m), weights r_m^- = (-r_m^w, r_m^t)) adds the load A (Z t_m^- - r_m^-). Outgoing
# amplitudes b = Phi^-1 (t - A t_m^-), power P_k = (omega / 2) Im(r_k . conj t_k) |b_k|^2 [W] (the exterior flux; only
# real-beta modes carry power, and their cross terms vanish), so the discrete power balance is exact (lossless).
# Scaled unknowns: Hermite slope dofs x ell (the mean strip width; basis / ell, since the line_fem slope basis is O(h))
# and the dn w traces x ell, lambda in units 1 / ell^2 (unscaled, the slope blocks sat ~h^4 below w's and eig returned
# huge spurious roots as mode 1). The DtN keeps all 2 n modes (truncating breaks the exact power balance: R is complex
# per mode); mode_count only limits the reported / incident modes. Mode projections on a plate guide
# (plate_projection_profiles, ports.py header) fit the displacement shapes phi_k of such a strip.
from dataclasses import dataclass

import numpy as np

from ...fem.elements import lagrange_values
from ...fem.indicators import edge_sides
from ...fem.line_fem import assemble_line_matrix, end_dofs, evaluate_line, line_dofs
from .bending_fem import PLATE_PENALTY, p2_derivatives
from .guide_modes import StripPortTerms, backward_modes, guide_modes, mode_flux, normalized_shapes, outgoing_beta
from .ports import PORT_UNIFORM_RTOL, PortBase

WALL_KINDS = ('clamped', 'supported', 'symmetry', 'free')
# clamped: w held, w' by Nitsche (PlateStrip.wall_nitsche) as the 2D clamped edges, so an unresolved boundary layer
# sqrt(D / T) behaves alike on both sides of the port
_HELD = {'clamped': (True, False), 'supported': (True, False), 'symmetry': (False, True), 'free': (False, False)}
PLATE_PORT_DEGREE = 6        # Gauss degree along the port edges (Hermite cubic x P2 value: exact on straight edges)


@dataclass(frozen=True, eq=False)
class PlateStrip:
    """Hermite cubic strip across a plate port: line dofs on its nodes s [m], the free dofs (walls held by kind), their
    basis scale (1 for w, 1 / ell for w': unknowns w, ell w'), the value rows, the scaled unit mass int N N of the free
    block (trace projection) and the wall kinds."""
    dofs: object
    free: np.ndarray
    scale: np.ndarray
    length_scale: float
    value_rows: np.ndarray       # rows of the free numbering that are w dofs
    mass: np.ndarray
    wall_kinds: tuple

    @property
    def size(self) -> int:
        return int(self.free.size)

    def basis_at(self, positions, derivative=0) -> np.ndarray:
        """(len(positions), size) scaled free basis d^derivative N_f / ds^derivative x scale_f at s [m] on the strip."""
        basis = _free_basis(self.dofs, self.free, positions, derivative)
        if np.isnan(basis).any():
            raise ValueError('plate port: a trace point lies off the strip')
        return basis * self.scale[None, :]

    def matrix(self, coefficient, test, trial) -> np.ndarray:
        """Scaled dense free block of int c d^test N d^trial N ds (c a number or per strip element)."""
        dense = assemble_line_matrix(self.dofs, coefficient, test, trial).toarray()[np.ix_(self.free, self.free)]
        return self.scale[:, None] * dense * self.scale[None, :]


def _free_basis(dofs, free, positions, derivative=0) -> np.ndarray:
    """(len(positions), len(free)) d^derivative N_f / ds^derivative of the free dofs at s [m] (a node: the upper
    element, the last node the last element; NaN off the strip)."""
    positions = np.asarray(positions, dtype=np.float64).ravel()
    basis = np.empty((positions.size, free.size))
    unit = np.zeros(dofs.n_dofs)
    for column, dof in enumerate(free):
        unit[dof] = 1.0
        basis[:, column] = evaluate_line(dofs, unit, positions, derivative)
        unit[dof] = 0.0
    return basis


def _wall_nitsche(strip, rigidity) -> np.ndarray:
    """(n, n) scaled K0 part of the clamped walls: bending_fem's one-sided Nitsche edge terms on the wall line, D_wall
    [-n (c g^T + g c^T) + (PLATE_PENALTY / width) g g^T] with g = N', c = N'' at the wall node, n = -1 / +1 its outward
    sign along s, D_wall that of the wall element (M_nn = D w_ss there: w is held; no d derivatives, so the DtN
    weights are unchanged)."""
    dofs = strip.dofs
    terms = np.zeros((strip.size, strip.size), dtype=np.result_type(rigidity, np.float64))
    for kind, node, sign, width, wall in zip(strip.wall_kinds, (dofs.edges[0], dofs.edges[-1]), (-1.0, 1.0),
                                             (dofs.widths[0], dofs.widths[-1]), (rigidity[0], rigidity[-1])):
        if kind != 'clamped':
            continue
        slope = strip.basis_at([node], 1)[0]
        curvature = strip.basis_at([node], 2)[0]
        terms = terms + wall * (-sign * (np.outer(curvature, slope) + np.outer(slope, curvature))
                                + (PLATE_PENALTY / float(width)) * np.outer(slope, slope))
    return terms


def plate_strip(nodes, wall_kinds) -> PlateStrip:
    """PlateStrip on the nodes s [m] (sorted, unique) with wall_kinds (at the first node, at the last) of WALL_KINDS."""
    for kind in wall_kinds:
        if kind not in WALL_KINDS:
            raise ValueError(f"plate port: wall kind must be one of {', '.join(WALL_KINDS)}, got {kind!r}")
    dofs = line_dofs(np.unique(np.asarray(nodes, dtype=np.float64)), 'hermite', 3)
    held = np.concatenate([end_dofs(dofs, face, *_HELD[kind]) for face, kind in zip(('x_lo', 'x_hi'), wall_kinds)])
    free = np.setdiff1d(np.arange(dofs.n_dofs), held).astype(np.int64)
    if not free.size:
        raise ValueError('plate port: the strip has no free dofs (a port needs at least two edges)')
    length_scale = float(np.mean(dofs.widths))
    # unknowns w and ell w': the line_fem slope basis is h x O(1), so x ell would leave its blocks ~h^4 below w's
    scale = np.where(free % 2 == 1, 1.0 / length_scale, 1.0)
    unit = assemble_line_matrix(dofs, 1.0, 0, 0).toarray()[np.ix_(free, free)]
    return PlateStrip(dofs, free, scale, length_scale, np.flatnonzero(free % 2 == 0),
                      scale[:, None] * unit * scale[None, :], tuple(str(kind) for kind in wall_kinds))


@dataclass(frozen=True, eq=False)
class PlateGuide:
    """A PlateStrip with its medium (per strip element): the scaled dense free blocks second = K2 = int D N N, first =
    K1, static = int D N'' N'' + T_ss N' N' + the clamped walls' Nitsche terms, inertia = int rho_s N N and coupling C =
    int nu D N N'' (header)."""
    strip: PlateStrip
    second: np.ndarray
    first: np.ndarray
    static: np.ndarray
    inertia: np.ndarray
    coupling: np.ndarray

    def matrices(self) -> dict:
        return {'second': self.second, 'first': self.first, 'static': self.static, 'inertia': self.inertia,
                'coupling': self.coupling}


def plate_guide(strip, tension_normal, tension_transverse, density, rigidity, poisson) -> PlateGuide:
    """PlateGuide of per-strip-element T_nn, T_ss (1 + j eta) [N/m], rho_s [kg/m^2], D (1 + j eta) [N m] and nu (arrays
    in s order); ValueError unless D != 0 in every element (a port is all plate or all film)."""
    count = strip.dofs.n_elements
    arrays = [np.asarray(values).reshape(-1) for values in (tension_normal, tension_transverse, density, rigidity,
                                                            poisson)]
    if any(values.size != count for values in arrays):
        raise ValueError(f'plate port: the strip needs one medium value per strip element ({count})')
    tension_normal, tension_transverse, density, rigidity, poisson = arrays
    if np.any(rigidity == 0.0):
        raise ValueError('plate port: the bending stiffness is 0 in some port elements (a port cut is all plate or '
                         'all film: split it into sections)')
    coupling_weight = poisson.real * rigidity
    coupling = strip.matrix(coupling_weight, 0, 2)
    second = strip.matrix(rigidity, 0, 0)
    first = (strip.matrix(tension_normal, 0, 0) + strip.matrix(2.0 * (1.0 - poisson.real) * rigidity, 1, 1)
             - (coupling + coupling.T))
    static = (strip.matrix(rigidity, 2, 2) + _wall_nitsche(strip, rigidity) + strip.matrix(tension_transverse, 1, 1))
    return PlateGuide(strip, second, first, static, strip.matrix(density.real.astype(np.float64), 0, 0), coupling)


def _mode_traces(guide, squared, beta, shapes, omega) -> tuple:
    """(weights R (2 n, m), traces Phi (2 n, m), flux (m,)) of mode shapes (n, m) (header formulas, scaled)."""
    ell = guide.strip.length_scale
    curvature_part = (guide.second @ shapes) * squared[None, :]
    shear = curvature_part + guide.first @ shapes + guide.coupling.T @ shapes
    moment = curvature_part - guide.coupling @ shapes
    weights = np.vstack([(1j * beta)[None, :] * shear, moment / ell])
    traces = np.vstack([shapes, ell * (-1j * beta)[None, :] * shapes])
    return weights, traces, mode_flux(weights, traces, omega)


def strip_modes(guide, omega):
    """guide_modes.GuideModes of a PlateGuide at omega [rad/s] (real or complex; companion pencil, dense eig)."""
    squared, shapes = strip_shapes(guide, omega)
    size = guide.strip.size
    beta = outgoing_beta(squared, omega)
    weights, traces, flux = _mode_traces(guide, squared, beta, shapes, omega)
    backward = backward_modes(beta, flux, omega)
    if backward.any():   # a real beta whose flux points inward: the outgoing wave is the other sign
        beta = np.where(backward, -beta, beta)
        weights, traces, flux = _mode_traces(guide, squared, beta, shapes, omega)
    signs = np.concatenate([np.ones(size), -np.ones(size)])
    return guide_modes(omega, squared, beta, traces, weights, flux, signs, -signs)


def strip_shapes(guide, omega) -> tuple:
    """(lambda = beta^2 (2 n,) [1/m^2] by cut-off, displacement shapes (n, 2 n) at peak |w| 1) of a PlateGuide at
    omega [rad/s]: the companion pencil alone (no trace matrix, so no span check: a mode projection fits a few shapes
    and checks their Gram matrix itself, while a coarse strip's unresolved evanescent modes may leave the full trace
    matrix singular)."""
    import scipy.linalg
    strip = guide.strip
    zeroth = guide.static - (omega * omega) * guide.inertia
    ell, size = strip.length_scale, strip.size
    scaled_first, scaled_second = guide.first / ell ** 2, guide.second / ell ** 4     # lambda ell^2 = mu, dimensionless
    norm = max(float(np.abs(zeroth).max()), float(np.abs(scaled_first).max()), float(np.abs(scaled_second).max()))
    identity, zero = np.eye(size), np.zeros((size, size))
    left = np.block([[zero, identity], [-zeroth / norm, -scaled_first / norm]])
    right = np.block([[identity, zero], [zero, scaled_second / norm]])
    mu, vectors = scipy.linalg.eig(left, right)
    finite = np.isfinite(mu)
    if int(finite.sum()) != 2 * size:
        raise ValueError(f'plate port: the strip pencil has {int((~finite).sum())} infinite roots (singular bending '
                         'mass block)')
    mu, vectors = mu[finite], vectors[:, finite]
    small = np.abs(mu) <= 1.0
    shapes = np.where(small[None, :], vectors[:size], vectors[size:] / np.where(small, 1.0, mu)[None, :])
    squared = mu / ell ** 2
    order = np.lexsort((squared.imag, -squared.real))
    return squared[order], normalized_shapes(shapes[:, order], strip.value_rows)


def plate_projection_profiles(guide, omega, count, cross, cross_weights) -> np.ndarray:
    """(count, len(cross)) least-squares weights of a mode projection on a plate guide (ports.py header): row n x the
    weighted samples w(s_c) gives a_n of the first `count` strip modes by cut-off at a real omega [rad/s], their
    displacement shapes at peak |w| = 1; ValueError beyond the 2 n modes or for linearly dependent shapes."""
    squared, shapes = strip_shapes(guide, float(omega))
    if count > squared.size:
        raise ValueError(f'plate mode projection: mode_count {count} exceeds the {squared.size} strip modes of the '
                         'cross-section (two per free strip dof)')
    strip = guide.strip
    shapes = shapes[:, :count]                                                  # scaled basis coefficients
    values = strip.basis_at(cross) @ shapes                                     # (cross, count)
    weighted = np.conj(values) * np.asarray(cross_weights)[:, None]
    gram = weighted.T @ values
    if np.linalg.cond(gram) > 1e12:
        raise ValueError(f'plate mode projection: the first {count} plate strip mode shapes are (nearly) linearly '
                         'dependent across the guide at this frequency; lower mode_count')
    return np.linalg.solve(gram, weighted.T)


class PlatePort(StripPortTerms, PortBase):
    """Runtime of a port on a plate guide (bending_stiffness > 0 at its face): the film port's interface (positions,
    terms, outputs, medium, result extras; guide_modes.StripPortTerms) on the numeric strip modes (header); the DtN
    holds every strip mode, mode_count sets the reported modes and the incident range (numbered by cut-off on the drawn
    guide)."""

    def __init__(self, name, face, edges, start, width, mode_count, wall_kinds, incidents=(),
                 tension_tolerance=PORT_UNIFORM_RTOL, mirror_walls=(None, None)):
        # incidents numbered by cut-off on the drawn guide; positions = every system dof of the port elements
        self._init_guide(name, face, edges, start, width, mode_count, incidents, tension_tolerance, mirror_walls)
        self.wall_kinds = tuple(str(kind) for kind in wall_kinds)
        self.free_walls = tuple(kind == 'symmetry' for kind in self.wall_kinds)
        self.drive_scale = 1.0
        self.strip = None           # PlateStrip (built at the first assembly: the edges are fixed)
        self._trace_map = None      # real (2 n, len(positions)): scaled strip traces (w, ell dn w) of the FE dofs
        self._guide = None          # PlateGuide (the medium of the cut)
        self._cached = None         # GuideModes of the last omega

    def assemble(self, dofs) -> None:
        """Positions (every system dof of the port's elements: dn v is one-sided) and the trace map Pi: L2 projection of
        the w trace and of dn w (outward) onto the free strip space on the port's edge nodes; the guide of the medium
        set (set_medium: T_nn, T_ss (1 + j eta) [N/m], rho_s [kg/m^2], D (1 + j eta) [N m], nu per edge)."""
        mesh = dofs.mesh
        inside = dofs.element_position >= 0
        sides = edge_sides(mesh, self.edges, inside, 2, PLATE_PORT_DEGREE)
        if len(sides.edges) != len(self.edges) or (sides.elements[:, 1] >= 0).any():
            raise ValueError(f"port '{self.name}': every port edge needs exactly one active element")
        elements = sides.elements[:, 0]
        local = dofs.element_dofs[dofs.element_position[elements]]                  # (k, 6)
        reference = sides.reference_points(0)
        values = lagrange_values(2, reference)                                       # (k, q, 6)
        gradients, _, _ = p2_derivatives(mesh, elements, reference)
        slopes = np.einsum('kqac,kqc->kqa', gradients, sides.normals)              # outward dn of the basis
        if self.strip is None:
            self.strip = plate_strip(self._edge_nodes(mesh), self.wall_kinds)
        basis = self.strip.basis_at(sides.points[..., self.tangent_axis])             # (k q, n)
        positions, inverse = np.unique(local, return_inverse=True)
        inverse = inverse.reshape(local.shape)
        count, points = len(elements), sides.points.shape[1]
        rows = np.broadcast_to(np.arange(count * points).reshape(count, points, 1), values.shape)
        columns = np.broadcast_to(inverse[:, None, :], values.shape)
        weighted = sides.weights[:, :, None]
        flat = (rows * positions.size + columns).ravel()   # bincount over the flat (point, position) index
        shape = (count * points, positions.size)
        trace_w = np.bincount(flat, weights=(values * weighted).ravel(), minlength=shape[0] * shape[1]).reshape(shape)
        trace_t = np.bincount(flat, weights=(slopes * weighted).ravel(), minlength=shape[0] * shape[1]).reshape(shape)
        mass = self.strip.mass
        projected_w = np.linalg.solve(mass, basis.T @ trace_w)
        projected_t = np.linalg.solve(mass, basis.T @ trace_t)
        self._trace_map = np.vstack([projected_w, self.strip.length_scale * projected_t])
        self.positions = positions.astype(np.int64)
        self._build_guide()

    def _new_guide(self, tension_normal, tension_transverse, density, rigidity, poisson):
        return plate_guide(self.strip, tension_normal, tension_transverse, density, rigidity, poisson)

    def _strip_modes(self, omega):
        return strip_modes(self._guide, omega)
