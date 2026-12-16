"""Thermoviscous acoustics on 2D triangles (the linearised Navier-Stokes, continuity and energy equations of a fluid at
rest, frequency domain): the Taylor-Hood velocity-pressure-temperature space (P2 v, P1 p, P2 T on geometry order 2;
planar or axisymmetric (r, z) with whole-ring weights) and the complex symmetric pencil A(omega) = S0 + j omega S1 of
its unknowns. Host numpy, scipy inside functions (via fem.assembly); no physics imports."""
# Equations (exp(+j omega t), v velocity, p pressure, T temperature, all acoustic perturbations):
#   momentum   j omega rho v = -grad p + div tau,   tau = 2 mu eps(v) + (mu_B - 2 mu / 3) (div v) I
#   continuity j omega (beta p - a T) + div v = 0,   beta = gamma / (rho c^2) (isothermal compressibility)
#   energy     j omega rho c_p T - kappa lap T = j omega a T0 p,   a = sqrt((gamma - 1) c_p / T0) / c
# (an ideal gas: a = 1 / T0, the expansion coefficient; a^2 T0 = (gamma - 1) c_p / c^2). Weak forms tested with w, q,
# s and the rows ordered momentum, -continuity, -energy / T0 make the pencil complex symmetric:
#   S0 = [[K_v, -B^T, 0], [-B, 0, 0], [0, 0, -(kappa / T0) K_T]]
#   S1 = [[M_rho, 0, 0], [0, -M_beta, C_a], [0, C_a^T, -(rho c_p / T0) M_T]]
# with K_v = int tau(v) : eps(w) (fem.elasticity's stiffness with lambda = mu_B - 2 mu / 3: c11 = c22 = c33 = lambda + 2
# mu, c12 = c13 = c23 = lambda, c66 = mu), M_rho its consistent mass, B_ij = int N_p,i div N_v,j (fem.mixed_elasticity:
# the trace of the strain rows, axisymmetric with the hoop u_r / r), M_beta = int beta N_p N_p, C_a = int a N_p N_T, K_T
# / M_T the scalar P2 stiffness / mass. The natural boundary term of the momentum rows is int (sigma n) . w ds, sigma =
# -p I + tau (a traction load), of the energy rows int kappa dT/dn s ds (0: adiabatic). Without thermal coupling (gamma
# = 1 or kappa = 0) the T field is dropped: the continuity row keeps the adiabatic compressibility 1 / (rho c^2)
# (eliminating T of kappa = 0: beta - a^2 T0 / (rho c_p) = 1 / (rho c^2); gamma = 1: a = 0). Weights: every block
# carries the fem.elasticity ring weights (axisymmetric x 2 pi r: RING); the fem.assembly scalar blocks carry x r only
# and are scaled by RING here. Layout [v interleaved 2 d + component (n_u scalar dofs) | p (n_p) | T (n_u)]: the
# temperature shares the velocity's P2 map.
from dataclasses import dataclass

import numpy as np

from .assembly import _to_csr, append_blocks, assemble_mass, assemble_stiffness, pattern_sum
from .dofs import lagrange_dofs
from .elasticity import (COMPONENTS, RING, _groups, _weights, assemble_elastic_mass, assemble_elastic_stiffness)
from .elements import element_geometry, lagrange_basis
from .mixed_elasticity import PRESSURE_LOCAL, assemble_pressure_terms, embedded, pressure_space

MIXED_PLANAR_DEGREE = 4   # planar rule of the P1 x P1 / P1 x P2 mixed masses (exact on straight elements: degree 3)


@dataclass(frozen=True, eq=False)
class ThermoviscousSpace:
    """Velocity / temperature P2 DofMap `velocity` (geometry order 2) on the active elements, the one-group P1
    `pressure` (fem.mixed_elasticity.PressureSpace) and `thermal`: whether the T block exists (module header)."""
    velocity: object
    pressure: object
    thermal: bool

    @property
    def n_u(self) -> int:
        """Scalar P2 dofs (velocity per component, temperature)."""
        return int(self.velocity.n_dofs)

    @property
    def n_p(self) -> int:
        return int(self.pressure.n_dofs)

    @property
    def pressure_offset(self) -> int:
        return COMPONENTS * self.n_u

    @property
    def temperature_offset(self) -> int:
        """First T unknown (= n_dofs without the thermal block)."""
        return COMPONENTS * self.n_u + self.n_p

    @property
    def n_dofs(self) -> int:
        return self.temperature_offset + (self.n_u if self.thermal else 0)

    def velocity_unknowns(self, scalar_dofs, component) -> np.ndarray:
        """Int64 unknowns of a velocity component (0 x / r, 1 y / z) at scalar P2 dofs."""
        return COMPONENTS * np.asarray(scalar_dofs, dtype=np.int64) + int(component)

    def temperature_unknowns(self, scalar_dofs) -> np.ndarray:
        """Int64 unknowns of the temperature at scalar P2 dofs (ValueError without the thermal block)."""
        if not self.thermal:
            raise ValueError('thermoviscous space: no temperature unknowns (gamma = 1 or kappa = 0 drops T)')
        return self.temperature_offset + np.asarray(scalar_dofs, dtype=np.int64)

    def split(self, solution) -> tuple:
        """(v (n_u, 2), p (n_p,), T (n_u,) or None) views of a solution over every unknown."""
        solution = np.asarray(solution)
        if solution.shape != (self.n_dofs,):
            raise ValueError(f'thermoviscous space: a solution of shape {solution.shape}, expected ({self.n_dofs},)')
        velocity = solution[:self.pressure_offset].reshape(self.n_u, COMPONENTS)
        pressure = solution[self.pressure_offset:self.temperature_offset]
        temperature = solution[self.temperature_offset:] if self.thermal else None
        return velocity, pressure, temperature


def thermoviscous_space(mesh, active, thermal=True) -> ThermoviscousSpace:
    """ThermoviscousSpace on the bool-masked active elements (ValueError when none is active)."""
    active = np.asarray(active, dtype=bool)
    if active.shape != (mesh.n_elements,):
        raise ValueError(f'thermoviscous_space: active has shape {active.shape}, expected ({mesh.n_elements},)')
    if not active.any():
        raise ValueError('thermoviscous_space: no active element')
    velocity = lagrange_dofs(mesh, 2, elements=active, geometry_order=2)
    groups = np.where(active, 0, -1).astype(np.int64)
    return ThermoviscousSpace(velocity, pressure_space(velocity, groups, 1), bool(thermal))


def _element_values(coefficient, elements) -> np.ndarray:
    """(m, 1) per-element values of a number or a per-mesh-element array at mesh elements."""
    if np.ndim(coefficient) == 0:
        return np.full((len(elements), 1), float(coefficient))
    return np.asarray(coefficient, dtype=np.float64)[elements][:, None]


def assemble_mixed_mass(space, coefficient, *, trial='pressure', axisymmetric=False):
    """CSR (n_p, n_p) of int c N_p,i N_p,j dV (trial 'pressure') or (n_p, n_u) of int c N_p,i N_T,j dV (trial
    'temperature': the P2 map) with the fem.elasticity ring weights (axisymmetric x 2 pi r, its rule degree) and c a
    number or per mesh element; one GEMM per element chunk (the basis products against the weights)."""
    if trial not in ('pressure', 'temperature'):
        raise ValueError(f"assemble_mixed_mass: trial must be 'pressure' or 'temperature', got {trial!r}")
    dofs, pressure = space.velocity, space.pressure
    table = pressure.element_table[dofs.elements]   # (m_u, 3) global pressure dofs per velocity-map element position
    n_columns = space.n_p if trial == 'pressure' else space.n_u
    rows, cols, values = [], [], []
    for positions, rule in _groups(dofs, axisymmetric, MIXED_PLANAR_DEGREE):
        elements = dofs.elements[positions]
        geometry = element_geometry(dofs.mesh, elements, rule.points, dofs.geometry_order)
        weights = _weights(geometry, rule, axisymmetric) * _element_values(coefficient, elements)   # (m, q)
        test = lagrange_basis(1, rule.points)[0]                                                   # (q, 3)
        trial_basis = test if trial == 'pressure' else lagrange_basis(2, rule.points)[0]           # (q, n)
        products = (test[:, :, None] * trial_basis[:, None, :]).reshape(len(test), -1)
        blocks = (weights @ products).reshape(len(positions), PRESSURE_LOCAL, trial_basis.shape[1])
        columns = table[positions] if trial == 'pressure' else dofs.element_dofs[positions]
        append_blocks(rows, cols, values, table[positions], blocks, columns)
    return _to_csr(rows, cols, values, (space.n_p, n_columns))


def fluid_coefficients(rho, speed, gamma, c_p, T0) -> tuple:
    """(beta, a) per element (arrays like rho / speed): beta = gamma / (rho c^2), a = sqrt((gamma - 1) c_p / T0) / c
    (module header; 0 off the fluid); the adiabatic compressibility of the two-field form is beta - a^2 T0 / (rho c_p)
    = 1 / (rho c^2)."""
    rho, speed = np.asarray(rho, dtype=np.float64), np.asarray(speed, dtype=np.float64)
    if not (gamma >= 1.0 and c_p > 0.0 and T0 > 0.0):
        raise ValueError(f'thermoviscous: needs gamma >= 1, c_p > 0 and T0 > 0, got gamma {gamma!r}, c_p {c_p!r}, '
                         f'T0 {T0!r}')
    stiffness = rho * speed * speed
    fluid = np.isfinite(stiffness) & (stiffness > 0.0)   # 0 off the fluid (never read: the blocks index active ones)
    beta = np.divide(gamma, stiffness, out=np.zeros_like(stiffness), where=fluid)
    a = np.divide(np.sqrt((gamma - 1.0) * c_p / T0), speed, out=np.zeros_like(stiffness), where=fluid)
    return beta, a


def assemble_pencil(space, rho, speed, mu, mu_B, kappa, c_p, gamma, T0, *, axisymmetric=False) -> tuple:
    """(S0, S1, B_rows) host CSRs (n, n) of A(omega) = S0 + j omega S1 (module header) and the pressure rows' coupling
    B embedded at (pressure_offset, 0) (a SchurScaleTerm's matrix); rho, speed per mesh element (> 0 on the active
    ones), the fluid constants numbers. Without space.thermal the continuity row takes 1 / (rho c^2). Every block is
    embedded (fem.mixed_elasticity.embedded) and summed by fem.assembly.pattern_sum: explicit zeros kept, the pattern
    independent of the values."""
    if not (mu > 0.0 and mu_B >= 0.0 and kappa >= 0.0):
        raise ValueError(f'thermoviscous: needs mu > 0, mu_B >= 0 and kappa >= 0, got {mu!r}, {mu_B!r}, {kappa!r}')
    rho = np.asarray(rho, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    elements = space.velocity.elements
    if not (np.all(rho[elements] > 0.0) and np.all(speed[elements] > 0.0)):
        raise ValueError('thermoviscous: every active element needs rho > 0 and sound_speed > 0')
    dofs, n, n_u2 = space.velocity, space.n_dofs, space.pressure_offset
    lame = mu_B - 2.0 * mu / 3.0
    normal = lame + 2.0 * mu
    viscous = {'c11': normal, 'c22': normal, 'c33': normal, 'c12': lame, 'c13': lame, 'c23': lame, 'c66': mu}
    stiffness = assemble_elastic_stiffness(dofs, viscous, axisymmetric=axisymmetric)
    inertia = assemble_elastic_mass(dofs, rho, axisymmetric=axisymmetric)
    coupling = assemble_pressure_terms(dofs, space.pressure, axisymmetric=axisymmetric)[0]   # B (n_p, 2 n_u)
    negative_coupling = -coupling
    s0 = [embedded(stiffness, n), embedded(negative_coupling, n, row_offset=n_u2),
          embedded(negative_coupling.T.tocsr(), n, column_offset=n_u2)]
    s1 = [embedded(inertia, n)]
    if space.thermal:
        beta, a = fluid_coefficients(rho, speed, gamma, c_p, T0)
        compressibility = assemble_mixed_mass(space, beta, axisymmetric=axisymmetric)
        expansion = assemble_mixed_mass(space, a, trial='temperature', axisymmetric=axisymmetric)   # C_a (n_p, n_u)
        ring = RING if axisymmetric else 1.0   # fem.assembly carries x r only
        conduction = assemble_stiffness(dofs, ring * kappa / T0, axisymmetric=axisymmetric)
        heat = np.where(np.isfinite(rho), ring * rho * c_p / T0, 0.0)
        capacity = assemble_mass(dofs, heat, axisymmetric=axisymmetric)
        t0 = space.temperature_offset
        s0.append(embedded(-conduction, n, row_offset=t0, column_offset=t0))
        s1 += [embedded(-compressibility, n, row_offset=n_u2, column_offset=n_u2),
               embedded(expansion, n, row_offset=n_u2, column_offset=t0),
               embedded(expansion.T.tocsr(), n, row_offset=t0, column_offset=n_u2),
               embedded(-capacity, n, row_offset=t0, column_offset=t0)]
    else:
        modulus = rho * speed * speed
        fluid = np.isfinite(modulus) & (modulus > 0.0)
        adiabatic = np.divide(1.0, modulus, out=np.zeros_like(modulus), where=fluid)
        compressibility = assemble_mixed_mass(space, adiabatic, axisymmetric=axisymmetric)
        s1.append(embedded(-compressibility, n, row_offset=n_u2, column_offset=n_u2))
    return pattern_sum(s0), pattern_sum(s1), embedded(coupling, n, row_offset=n_u2)
