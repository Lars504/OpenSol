"""Monolithic magneto-elastic system of magnetostrictive_vibration on triangle meshes: the displacement u (vector
Lagrange, plane strain or axisymmetric (r, z)) and the magnetic vector potential A (planar A_z, axisymmetric A_phi) on
one Lagrange P1 / P2 dof map of the window elements, coupled through a magneto-elastic material law per element
(magnetoelastic_law.MagnetoelasticLaw, or the linear LinearMagnetoelasticLaw of non-magnetostrictive material): the
static residual / tangent (Newton about the bias), the bias tangent split into elastic, coupling and magnetic parts,
the inertia and eddy-current masses on one fixed pattern (so the harmonic operator of every frequency is a sum of
data arrays), the second-order (mixing) sources of two first-order states and the loads of coils, applied fields and
tractions; MagnetoelasticFields and tangent_blocks also serve the 3D system (vibration_system3d). Host numpy / scipy;
integrals per unit depth x `depth` (planar) or whole rings (axisymmetric, 2 pi r)."""
# Unknowns x = [u (2 n, interleaved 2 d + component); A (n)] over the n scalar dofs. Point state per quadrature point
# in the law's Voigt frame (xx, yy, zz, yz, xz, xy; engineering shear; B (x, y, z)): planar plane strain eps = (e_xx,
# e_yy, 0, 0, 0, g_xy), B = (B_x, B_y, 0); axisymmetric (r, z, phi) -> (x, y, z): eps = (e_rr, e_zz, e_tt, 0, 0, g_rz),
# B = (B_r, B_z, 0). The law's stress / field rows of those components are the energy-conjugate residual rows, so the
# tangent [[S^T C S, S^T G Q], [Q^T G^T S, Q^T N Q]] (S strain, Q curl operator) is symmetric. A residual / tangent
# R(x) = int S^T sigma + int Q^T H - loads; magnetic loads from curl H = J: int N J dV and the natural face term
# -s int N (n x H_applied)_z dS (s = +1 planar, -1 axisymmetric: A_phi in the drawing plane (r, z) has the opposite
# handedness of A_z: B = (-dA/dz, dA/dr + A / r)). Eddy currents: J_eddy = -j omega sigma A adds j omega int sigma N N.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import MU0
from ...fem.assembly import _element_groups, _to_csr, append_blocks, assemble_edge_load, scatter_local
from ...fem.dofs import lagrange_dofs
from ...fem.elasticity import strain_operator, vector_dofs
from ...fem.elements import REFERENCE_VERTICES, element_geometry, lagrange_basis, physical_gradients
from ...fem.fixed_pattern import scatter_add
from ...fem.magnetostatics import curl_operator
from ...fem.mesher import window_inset

RING = 2.0 * math.pi
AXISYMMETRIC_DEGREE = 6                 # rule of the hoop (1 / r) integrands, as fem.elasticity
PLANAR_STRAIN_ROWS = (0, 1, 5)          # law Voigt rows of the planar strain rows (xx, yy, g_xy)
AXISYMMETRIC_STRAIN_ROWS = (0, 1, 2, 5)  # rr, zz, tt (law z = hoop), g_rz
FLUX_ROWS = (0, 1)                      # law B components of the in-plane flux density
VOIGT = 6


# ---- material laws ----
class LinearMagnetoelasticLaw:
    """MagnetoelasticLaw contract of a non-magnetostrictive element group: isotropic Hooke (E, nu; zero E = void, no
    stiffness) and a linear diagonal reluctivity 1 / (mu0 mu_ii); no coupling, no second order (linear = True lets the
    assembly skip the mixing source)."""
    linear = True

    def __init__(self, youngs_modulus, poisson_ratio, mu_xx, mu_yy, mu_zz=None):
        young, poisson = float(youngs_modulus), float(poisson_ratio)
        mu = (float(mu_xx), float(mu_yy), float(mu_xx if mu_zz is None else mu_zz))
        if not all(value > 0.0 and math.isfinite(value) for value in mu):
            raise ValueError(f'magnetoelastic law: relative permeabilities must be finite and > 0, got {mu}')
        if not (math.isfinite(young) and young >= 0.0 and -1.0 < poisson < 0.5):
            raise ValueError(f'magnetoelastic law: youngs_modulus {young} must be >= 0 and poisson_ratio {poisson} in '
                             '(-1, 0.5)')
        lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        shear = young / (2.0 * (1.0 + poisson))
        stiffness = np.zeros((VOIGT, VOIGT))
        stiffness[:3, :3] = lam
        stiffness[[0, 1, 2], [0, 1, 2]] += 2.0 * shear
        stiffness[[3, 4, 5], [3, 4, 5]] = shear
        self.stiffness = stiffness
        self.reluctivity = np.array([1.0 / (MU0 * value) for value in mu])

    def free_strain(self, B):
        return np.zeros((len(B), VOIGT))

    def energy(self, eps, B):
        return 0.5 * np.einsum('ni,ij,nj->n', eps, self.stiffness, eps) + 0.5 * (B * B) @ self.reluctivity

    def stress(self, eps, B):
        return eps @ self.stiffness

    def field(self, eps, B):
        return B * self.reluctivity

    def stress_and_field(self, eps, B):
        return eps @ self.stiffness, B * self.reluctivity

    def tangents(self, eps, B):
        count = len(eps)
        return (np.broadcast_to(self.stiffness, (count, VOIGT, VOIGT)), np.zeros((count, VOIGT, 3)),
                np.broadcast_to(np.diag(self.reluctivity), (count, 3, 3)))

    def second_order(self, eps, B, eps1, B1, eps2, B2):
        return np.zeros((len(eps), VOIGT)), np.zeros((len(eps), 3))


def magnetostrictive_law(youngs_modulus, poisson_ratio, mu_r, saturation_polarization, magnetostriction=None,
                         magnetostriction_100=None, magnetostriction_111=None):
    """MagnetoelasticLaw of one magnetostrictive material (magnetoelastic_law.py, 'tanh' saturation curve): isotropic
    (lambda_s = magnetostriction) or cubic with crystal axes along the model axes (lambda_100, lambda_111), Hooke
    stiffness from E, nu, initial relative permeability mu_r (>= 1) and saturation polarisation J_s [T] (> 0: the free
    strain eps_m(m) is scaled by m = M / Ms, so J_s is needed even well below saturation). The one place that maps this
    physics' material values onto law_from_params (the self-tests build their reference law here too)."""
    from .magnetoelastic_law import law_from_params

    if not (saturation_polarization and float(saturation_polarization) > 0.0):
        raise ValueError(f'a magnetostrictive material needs saturation_polarization > 0 T, got '
                         f'{saturation_polarization!r}')
    arguments = {'youngs_modulus': float(youngs_modulus), 'poisson_ratio': float(poisson_ratio),
                 'relative_permeability': float(mu_r), 'saturation_polarization': float(saturation_polarization)}
    if magnetostriction_100 is not None or magnetostriction_111 is not None:
        arguments['lambda_100'] = float(magnetostriction_100 or 0.0)
        arguments['lambda_111'] = float(magnetostriction_111 or 0.0)
    else:
        arguments['magnetostriction'] = float(magnetostriction or 0.0)
    return law_from_params(**arguments)


# ---- quadrature blocks ----
@dataclass(frozen=True, eq=False)
class VibrationBlock:
    """One element chunk at its rule: mesh elements (m,), scalar dofs (m, n), system indices (m, 3 n) (u interleaved,
    then A), weights w det J x depth (x 2 pi r axisymmetric) (m, q), points (m, q, 2), basis (q, n), strain operator
    (m, q, k, 2 n) and curl operator (m, q, 2, n)."""
    elements: np.ndarray
    scalar: np.ndarray
    local: np.ndarray
    weights: np.ndarray
    points: np.ndarray
    basis: np.ndarray
    strain: np.ndarray
    curl: np.ndarray


@dataclass(frozen=True, eq=False)
class PointStates:
    """Law-frame states of one block: eps (m, q, 6), B (m, q, 3) (real or complex); A (m, q, 3) in 3D (its gauge
    term), None in 2D."""
    eps: np.ndarray
    B: np.ndarray
    A: np.ndarray = None


@dataclass(frozen=True, eq=False)
class BiasTangent:
    """Bias operator parts on one fixed pattern (scipy CSR, 3 n square, explicit zeros kept): elastic (S^T C S),
    elastic times the element loss factor, coupling (S^T G Q + transpose), magnetic (Q^T N Q), inertia (rho N N on u)
    and eddy mass (sigma N N on A)."""
    elastic: object
    elastic_loss: object
    coupling: object
    magnetic: object
    inertia: object
    eddy: object

    def static(self):
        """The static tangent elastic + coupling + magnetic (CSR, same pattern)."""
        return _summed((self.elastic, self.coupling, self.magnetic), (1.0, 1.0, 1.0))

    def harmonic(self, omega, rayleigh_alpha=0.0, rayleigh_beta=0.0):
        """K(omega) = elastic (1 + j eta + j omega beta) + coupling + magnetic + j omega sigma M - omega^2 (1 - j
        alpha / omega) rho M (CSR on the pattern; real at omega = 0)."""
        omega = float(omega)
        matrices = (self.elastic, self.elastic_loss, self.coupling, self.magnetic, self.inertia, self.eddy)
        coefficients = (1.0 + 1j * omega * rayleigh_beta, 1j, 1.0, 1.0, -omega * omega + 1j * omega * rayleigh_alpha,
                        1j * omega)
        if omega == 0.0 and not self.elastic_loss.data.any():
            coefficients = (1.0, 0.0, 1.0, 1.0, 0.0, 0.0)
        return _summed(matrices, coefficients)


def _summed(matrices, coefficients):
    """CSR sum c_k M_k of matrices on one canonical pattern (data arrays only; real when every c_k is real)."""
    import scipy.sparse

    first = matrices[0]
    complex_sum = any(isinstance(value, complex) and value.imag != 0.0 for value in coefficients)
    data = np.zeros(first.data.size, dtype=np.complex128 if complex_sum else np.float64)
    for matrix, coefficient in zip(matrices, coefficients):
        if coefficient != 0.0:
            data += (coefficient if complex_sum else float(np.real(coefficient))) * matrix.data
    return scipy.sparse.csr_matrix((data, first.indices, first.indptr), shape=first.shape)


def tangent_blocks(weights, strain, curl, stiffness, coupling, reluctivity) -> tuple:
    """(K_uu = S^T C S (m, a, a), K_uA = S^T G Q (m, a, b), K_AA = Q^T N Q (m, b, b)) summed over the rule points:
    weights (m, q), strain S (m, q, k, a), curl Q (m, q, c, b), C (m, q, k, k), G (m, q, k, c), N (m, q, c, c);
    strain None (elements without a solid): (None, None, K_AA)."""
    m = len(weights)

    def stacked(operator):
        return operator.reshape(m, -1, operator.shape[-1])
    test_curl = stacked(curl * weights[:, :, None, None]).transpose(0, 2, 1)
    K_aa = test_curl @ stacked(np.matmul(reluctivity, curl))
    if strain is None:
        return None, None, K_aa
    test_strain = stacked(strain * weights[:, :, None, None]).transpose(0, 2, 1)
    return test_strain @ stacked(np.matmul(stiffness, strain)), test_strain @ stacked(np.matmul(coupling, curl)), K_aa


class MagnetoelasticFields:
    """What the 2D and 3D systems share: the laws per element and the integrals over point states. The class gives
    mesh, label, elements (window elements), n_unknowns, block_states(x) -> iterable of (block, PointStates) (block:
    elements (m,), weights (m, q), local (m, n)), nonlinear_states(vectors) -> iterable of (block, PointStates per
    vector) covering at least the elements of nonlinear laws, and _internal_local(block, state, sigma, field) -> (m, n)
    (state.A None: without the gauge term)."""

    def expect_order(self, runtime, free) -> None:
        """Hook: the counted elimination order (fem.dissection) of the operator on the unknowns `free` (ids) for a
        runtime's SuperLU; triangles: its minimum degree."""

    def set_laws(self, laws, law_index):
        self.laws = list(laws)
        self.law_index = np.asarray(law_index, dtype=np.int64)
        missing = self.law_index[self.elements] < 0
        if missing.any():
            raise ValueError(f'{self.label}: {int(missing.sum())} window element(s) have no material law')

    def _groups(self, block):
        """[(law, bool (m,) element selection)] of the laws present in a block."""
        ids = self.law_index[block.elements]
        return [(self.laws[int(index)], ids == index) for index in np.unique(ids)]

    def _law_values(self, block, state, tangents):
        """(sigma (m, q, 6), H (m, q, 3)[, C (m, q, 6, 6), G (m, q, 6, 3), N (m, q, 3, 3)]) of a block's points."""
        m, q = block.weights.shape
        sigma = np.empty((m, q, VOIGT))
        field = np.empty((m, q, 3))
        if tangents:
            stiffness = np.empty((m, q, VOIGT, VOIGT))
            coupling = np.empty((m, q, VOIGT, 3))
            reluctivity = np.empty((m, q, 3, 3))
        for law, selection in self._groups(block):
            eps = state.eps[selection].reshape(-1, VOIGT)
            flux = state.B[selection].reshape(-1, 3)
            count = int(selection.sum())
            values, h = law.stress_and_field(eps, flux)
            sigma[selection] = np.asarray(values, dtype=np.float64).reshape(count, q, VOIGT)
            field[selection] = np.asarray(h, dtype=np.float64).reshape(count, q, 3)
            if tangents:
                C, G, N = law.tangents(eps, flux)
                stiffness[selection] = np.asarray(C, dtype=np.float64).reshape(count, q, VOIGT, VOIGT)
                coupling[selection] = np.asarray(G, dtype=np.float64).reshape(count, q, VOIGT, 3)
                reluctivity[selection] = np.asarray(N, dtype=np.float64).reshape(count, q, 3, 3)
        if tangents:
            return sigma, field, stiffness, coupling, reluctivity
        return sigma, field

    @staticmethod
    def _square(K_uu=None, K_ua=None, K_aa=None, n_vector=0, n_scalar=0, count=0):
        """(m, n, n) local blocks (n = n_vector + n_scalar) with the given parts (others zero: one pattern for every
        part)."""
        local = np.zeros((count, n_vector + n_scalar, n_vector + n_scalar))
        if K_uu is not None:
            local[:, :n_vector, :n_vector] = K_uu
        if K_ua is not None:
            local[:, :n_vector, n_vector:] = K_ua
            local[:, n_vector:, :n_vector] = K_ua.transpose(0, 2, 1)
        if K_aa is not None:
            local[:, n_vector:, n_vector:] = K_aa
        return local

    def residual(self, x, loads) -> np.ndarray:
        """R = F_int(x) - loads at a real state x (line search: no tangent)."""
        internal = np.zeros(self.n_unknowns)
        for block, state in self.block_states(x):
            sigma, field = self._law_values(block, state, False)
            scatter_add(internal, block.local, self._internal_local(block, state, sigma, field))
        return internal - loads

    def second_order_sources(self, bias, states, pairs) -> list:
        """[R''[x_a, x_b] (n_unknowns,) complex128] per pair (a, b, conjugate x_b) of indices into the first-order
        system vectors `states` (complex) at the real bias state: int S^T sigma2 + int Q^T H2 with (sigma2, H2) =
        law.second_order, bilinear, no factor 1/2 (vibration_common applies it). Linear laws have none."""
        results = [np.zeros(self.n_unknowns, dtype=np.complex128) for _ in pairs]
        vectors = (np.asarray(bias, dtype=np.float64), *(np.asarray(x, dtype=np.complex128) for x in states))
        for block, (state, *perturbations) in self.nonlinear_states(vectors):
            groups = [(law, selection) for law, selection in self._groups(block) if not getattr(law, 'linear', False)]
            if not groups:
                continue
            m, q = block.weights.shape
            gauge_free = PointStates(state.eps, state.B)   # the gauge term is linear in A: no second derivative
            for result, (first, second, conjugate) in zip(results, pairs):
                sigma = np.zeros((m, q, VOIGT), dtype=np.complex128)
                field = np.zeros((m, q, 3), dtype=np.complex128)
                for law, selection in groups:
                    (eps, flux), (eps_a, flux_a), (eps_b, flux_b) = (
                        (values.eps[selection].reshape(-1, VOIGT), values.B[selection].reshape(-1, 3))
                        for values in (state, perturbations[first], perturbations[second]))
                    if conjugate:
                        eps_b, flux_b = np.conj(eps_b), np.conj(flux_b)
                    s2, h2 = law.second_order(eps, flux, eps_a, flux_a, eps_b, flux_b)
                    sigma[selection] = np.asarray(s2).reshape(-1, q, VOIGT)
                    field[selection] = np.asarray(h2).reshape(-1, q, 3)
                scatter_add(result, block.local, self._internal_local(block, gauge_free, sigma, field))
        return results

    def energy(self, x) -> float:
        """Free energy int psi dV of a real state x."""
        total = 0.0
        for block, state in self.block_states(x):
            m, q = block.weights.shape
            for law, selection in self._groups(block):
                density = law.energy(state.eps[selection].reshape(-1, VOIGT), state.B[selection].reshape(-1, 3))
                total += float(np.sum(block.weights[selection] * np.asarray(density).reshape(-1, q)))
        return total

    def element_means(self, x) -> tuple:
        """(eps (n_mesh, 6), B (n_mesh, 3)) volume means per window element of a system vector x (0 elsewhere)."""
        x = np.asarray(x)
        eps = np.zeros((self.mesh.n_elements, VOIGT), dtype=x.dtype)
        flux = np.zeros((self.mesh.n_elements, 3), dtype=x.dtype)
        for block, state in self.block_states(x):
            total = block.weights.sum(axis=1)[:, None]
            eps[block.elements] = np.einsum('mq,mqk->mk', block.weights, state.eps) / total
            flux[block.elements] = np.einsum('mq,mqk->mk', block.weights, state.B) / total
        return eps, flux

    def element_law_means(self, x) -> tuple:
        """(sigma (n_mesh, 6), H (n_mesh, 3)) volume means per window element of the law at a real state x."""
        sigma = np.zeros((self.mesh.n_elements, VOIGT))
        field = np.zeros((self.mesh.n_elements, 3))
        for block, state in self.block_states(np.asarray(x, dtype=np.float64)):
            values, h = self._law_values(block, state, False)
            total = block.weights.sum(axis=1)[:, None]
            sigma[block.elements] = np.einsum('mq,mqk->mk', block.weights, values) / total
            field[block.elements] = np.einsum('mq,mqk->mk', block.weights, h) / total
        return sigma, field


class VibrationSystem(MagnetoelasticFields):
    """Dof map, quadrature blocks and per-element laws of the coupled (u, A) system (module header). laws: list of
    MagnetoelasticLaw objects, law_index (n_mesh_elements,) int64 position in laws per element (window elements
    only)."""

    def __init__(self, mesh, window_elements, order, axisymmetric, depth, label):
        self.mesh = mesh
        self.label = label
        self.axisymmetric = bool(axisymmetric)
        self.depth = RING if self.axisymmetric else float(depth)
        self.order = int(order)
        self.axis_tolerance = window_inset(mesh.window)   # points this close to r = 0 lie on the axis
        self.dofs = lagrange_dofs(mesh, self.order, elements=window_elements)
        self.n_scalar = int(self.dofs.n_dofs)
        self.elements = self.dofs.elements
        self.n_vector, self.n_potential = 2 * self.n_scalar, self.n_scalar
        self.n_unknowns = 3 * self.n_scalar
        self.rows = AXISYMMETRIC_STRAIN_ROWS if self.axisymmetric else PLANAR_STRAIN_ROWS
        degree = AXISYMMETRIC_DEGREE if self.axisymmetric else max(2 * self.order, 2)
        blocks = []
        for positions, rule in _element_groups(self.dofs, degree):
            elements = self.dofs.elements[positions]
            geometry = element_geometry(mesh, elements, rule.points, self.dofs.geometry_order)
            values, reference_gradients = lagrange_basis(self.order, rule.points)
            gradients = physical_gradients(reference_gradients, geometry.inverse)
            weights = rule.weights[None, :] * geometry.determinant
            weights = weights * (RING * geometry.points[..., 0] if self.axisymmetric else self.depth)
            scalar = self.dofs.element_dofs[positions]
            blocks.append(VibrationBlock(
                elements, scalar, np.concatenate([vector_dofs(scalar), 2 * self.n_scalar + scalar], axis=1), weights,
                geometry.points, values, strain_operator(values, gradients, geometry.points, self.axisymmetric),
                curl_operator(values, gradients, geometry.points, self.axisymmetric)))
        self.blocks = tuple(blocks)
        self.laws = []
        self.law_index = None

    # ---- index helpers ----
    def u_index(self, scalar_dofs, component) -> np.ndarray:
        return 2 * np.asarray(scalar_dofs, dtype=np.int64) + int(component)

    def a_index(self, scalar_dofs) -> np.ndarray:
        return 2 * self.n_scalar + np.asarray(scalar_dofs, dtype=np.int64)

    # ---- point states ----
    def point_states(self, x) -> list:
        """PointStates per block of a system vector x (3 n; real or complex)."""
        x = np.asarray(x)
        u = x[:2 * self.n_scalar]
        a = x[2 * self.n_scalar:]
        states = []
        for block in self.blocks:
            m, q = block.weights.shape
            eps = np.zeros((m, q, VOIGT), dtype=x.dtype)
            eps[..., self.rows] = np.einsum('mqki,mi->mqk', block.strain, u[block.local[:, :block.strain.shape[-1]]])
            flux = np.zeros((m, q, 3), dtype=x.dtype)
            flux[..., FLUX_ROWS] = np.einsum('mqci,mi->mqc', block.curl, a[block.scalar])
            states.append(PointStates(eps, flux))
        return states

    def block_states(self, x):
        """Iterable of (block, PointStates)."""
        return zip(self.blocks, self.point_states(x))

    def nonlinear_states(self, vectors):
        """Iterable of (block, (PointStates per system vector)) over every block."""
        return zip(self.blocks, zip(*(self.point_states(x) for x in vectors)))

    # ---- residual and tangent ----
    def _internal_local(self, block, state, sigma, field) -> np.ndarray:
        """(m, 3 n) int S^T sigma, int Q^T H of a block."""
        rows = list(self.rows)
        forces = np.einsum('mq,mqki,mqk->mi', block.weights, block.strain, sigma[..., rows])
        fluxes = np.einsum('mq,mqci,mqc->mi', block.weights, block.curl, field[..., list(FLUX_ROWS)])
        return np.concatenate([forces, fluxes], axis=1)

    def _tangent_parts(self, block, stiffness, coupling, reluctivity):
        """(K_uu (m, 2n, 2n), K_uA (m, 2n, n), K_AA (m, n, n)) of a block's tangents."""
        rows = list(self.rows)
        flux_rows = list(FLUX_ROWS)
        C = stiffness[:, :, rows][:, :, :, rows]
        G = coupling[:, :, rows][:, :, :, flux_rows]
        N = reluctivity[:, :, flux_rows][:, :, :, flux_rows]
        return tangent_blocks(block.weights, block.strain, block.curl, C, G, N)

    def residual_and_tangent(self, x, loads):
        """(R = F_int(x) - loads (3 n,), the full tangent CSR) at a real state x."""
        states = self.point_states(x)
        internal = np.zeros(self.n_unknowns)
        rows, cols, values = [], [], []
        for block, state in zip(self.blocks, states):
            sigma, field, stiffness, coupling, reluctivity = self._law_values(block, state, True)
            internal += scatter_local(self.n_unknowns, block.local, self._internal_local(block, state, sigma, field))
            K_uu, K_ua, K_aa = self._tangent_parts(block, stiffness, coupling, reluctivity)
            append_blocks(rows, cols, values, block.local,
                          self._square(K_uu, K_ua, K_aa, K_uu.shape[1], K_aa.shape[1], len(block.elements)))
        return internal - loads, _to_csr(rows, cols, values, (self.n_unknowns, self.n_unknowns))

    def bias_tangent(self, x, loss_factor, density, conductivity) -> BiasTangent:
        """BiasTangent at the bias state x; loss_factor, density, conductivity per mesh element (float64)."""
        states = self.point_states(x)
        lists = [([], [], []) for _ in range(6)]
        for block, state in zip(self.blocks, states):
            _, _, stiffness, coupling, reluctivity = self._law_values(block, state, True)
            K_uu, K_ua, K_aa = self._tangent_parts(block, stiffness, coupling, reluctivity)
            n_vector, n_scalar, count = K_uu.shape[1], K_aa.shape[1], len(block.elements)
            products = np.einsum('mq,qa,qb->mab', block.weights, block.basis, block.basis)   # int N_a N_b
            inertia = np.zeros((count, n_vector, n_vector))
            weighted = products * density[block.elements][:, None, None]
            inertia[:, 0::2, 0::2] = weighted
            inertia[:, 1::2, 1::2] = weighted
            parts = (self._square(K_uu=K_uu, n_vector=n_vector, n_scalar=n_scalar, count=count),
                     self._square(K_uu=K_uu * loss_factor[block.elements][:, None, None], n_vector=n_vector,
                                  n_scalar=n_scalar, count=count),
                     self._square(K_ua=K_ua, n_vector=n_vector, n_scalar=n_scalar, count=count),
                     self._square(K_aa=K_aa, n_vector=n_vector, n_scalar=n_scalar, count=count),
                     self._square(K_uu=inertia, n_vector=n_vector, n_scalar=n_scalar, count=count),
                     self._square(K_aa=products * conductivity[block.elements][:, None, None], n_vector=n_vector,
                                  n_scalar=n_scalar, count=count))
            for (rows, cols, values), local in zip(lists, parts):
                append_blocks(rows, cols, values, block.local, local)
        shape = (self.n_unknowns, self.n_unknowns)
        return BiasTangent(*(_to_csr(rows, cols, values, shape) for rows, cols, values in lists))

    # ---- loads ----
    def domain_load(self, element_mask, density) -> np.ndarray:
        """(n,) scalar-dof vector int N density dV over the masked mesh elements (density per mesh element or a
        number; the coil turns / area)."""
        density = np.broadcast_to(np.asarray(density, dtype=np.float64), (self.mesh.n_elements,))
        result = np.zeros(self.n_scalar)
        for block in self.blocks:
            weights = block.weights * (element_mask[block.elements] * density[block.elements])[:, None]
            if weights.any():
                result += scatter_local(self.n_scalar, block.scalar, weights @ block.basis)
        return result

    def edge_load(self, edges, value=1.0) -> np.ndarray:
        """(n,) scalar-dof vector int_edges N value dS (x depth; axisymmetric 2 pi r)."""
        return self.depth * assemble_edge_load(self.dofs, np.asarray(edges, dtype=np.int64), float(value),
                                               axisymmetric=self.axisymmetric)

    def element_measures(self) -> np.ndarray:
        """(n_mesh_elements,) int dV of each window element (x depth / whole rings); 0 elsewhere."""
        result = np.zeros(self.mesh.n_elements)
        for block in self.blocks:
            result[block.elements] = block.weights.sum(axis=1)
        return result

    # ---- outputs ----
    def node_values(self, x, node) -> dict:
        """{u_x, u_y, A, B_x, B_y} of a system vector at a mesh node (B: the mean over the window elements at the
        node of B at that corner; axisymmetric axis corners take the A / r -> dA/dr limit)."""
        x = np.asarray(x)
        node = int(node)
        scalar = self.dofs.node_dofs([node])
        if scalar.size != 1:
            raise ValueError(f'{self.label}: probe node {node} is not a node of the window elements')
        dof = int(scalar[0])
        triangles = self.mesh.triangles[self.dofs.elements][:, :3]
        positions, corners = np.nonzero(triangles == node)
        values, reference_gradients = lagrange_basis(self.order, REFERENCE_VERTICES)
        flux = []
        for position, corner in zip(positions, corners):
            element = self.dofs.elements[position]
            geometry = element_geometry(self.mesh, [element], REFERENCE_VERTICES[corner:corner + 1],
                                        self.dofs.geometry_order)
            gradients = physical_gradients(reference_gradients[corner:corner + 1], geometry.inverse)
            operator = curl_operator(values[corner:corner + 1], gradients, geometry.points, self.axisymmetric,
                                     axis_radius=self.axis_tolerance)
            local = x[self.a_index(self.dofs.element_dofs[position])]
            flux.append(np.einsum('ci,i->c', operator[0, 0], local))
        flux = np.mean(flux, axis=0)
        return {'u_x': x[2 * dof], 'u_y': x[2 * dof + 1], 'A': x[2 * self.n_scalar + dof], 'B_x': flux[0],
                'B_y': flux[1]}
