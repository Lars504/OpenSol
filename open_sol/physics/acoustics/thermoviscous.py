"""Thermoviscous losses of pressure_acoustics (frequency domain): the low-reduced-frequency (Zwikker-Kosten / Stinson)
effective density and bulk modulus of narrow slits, circular and rectangular ducts, the thermoviscous boundary-layer
impedance of rigid isothermal walls, classical (Stokes-Kirchhoff) fluid attenuation, and LossOperators, their
per-frequency operator terms on a fem.harmonic system (host numpy, scipy inside functions)."""
# Convention exp(+j omega t), as solver_harmonic_fem: the lossless operator a = 1 / rho, m = 1 / (rho c^2) is assembled
# once; each loss adds a fixed matrix X (unit stiffness / mass of its elements, or edge terms of its walls) times a
# complex coefficient c(omega) per frequency, through HarmonicSystemBase.frequency_terms (pattern inside K: a region's
# elements and a wall's edges are active fluid entities), so the factor plan / analysis is reused.
# Narrow region (low reduced frequency, Stinson 1991): viscous wavenumber k_v = sqrt(-j omega rho / mu), thermal
# k_t = sqrt(-j omega rho c_p / kappa); field functions F(k) of the cross-section (slit of gap h: tan(k h / 2) / (k h
# / 2); circular tube of radius a: 2 J1(k a) / (k a J0(k a)); rectangle a x b: the single series over the slit modes);
# 1 / rho_eff = (1 - F_v) / rho, 1 / K_eff = (1 + (gamma - 1) F_t) / (rho c^2): the cross-section mean velocity
# solves the 2D / axisymmetric pressure field along the duct axis. Wide-duct limit: 1 - F -> 1 - 2 / (lambda h) (slit).
# Boundary-layer impedance (rigid isothermal wall, Pierce / Berggren 2018): the normal velocity into the wall v_n =
# lap_t p / (j omega rho lambda_v) + j omega (gamma - 1) p / (rho c^2 lambda_t), lambda = (1 + j) / delta, delta_v =
# sqrt(2 mu / (omega rho)), delta_t = sqrt(2 kappa / (omega rho c_p)); in the weak form -int (1 / (rho lambda_v))
# grad_t q . grad_t p ds - omega^2 int (gamma - 1) / (rho c^2 lambda_t) q p ds (edge ends natural). Valid while delta
# << the radius of curvature and the duct width; it reproduces the wide-duct limit of the slit (selftest).
# Classical attenuation: p_tt = c^2 lap p + D lap p_t, D = ((4 / 3) mu + mu_B) / rho + (gamma - 1) kappa / (rho c_p);
# 1 / K_eff = 1 / (rho (c^2 + j omega D)), amplitude attenuation alpha ~ omega^2 D / (2 c^3).
import math
from dataclasses import dataclass

import numpy as np

from ...fem.assembly import pattern_sum
from ...fem.mesh import side_members

DUCT_SHAPES = ('slit', 'circular', 'rectangular')
RECTANGLE_MODES = 400      # odd slit modes summed in the rectangular-duct series (error ~ terms^-3)
_SMALL_ARGUMENT = 1e-3     # |w| below which the 1 - F series replace the closed forms (cancellation)
_LARGE_IMAGINARY = 300.0   # |Im w| beyond which tan(w) = +-j to double precision


@dataclass(frozen=True)
class FluidProperties:
    """Thermoviscous constants of a fluid: dynamic viscosity mu [Pa s], bulk viscosity mu_B [Pa s], thermal
    conductivity kappa [W/(m K)], specific heat c_p [J/(kg K)], ratio of specific heats gamma [1]."""
    viscosity: float
    conductivity: float
    heat_capacity: float
    gamma: float
    bulk_viscosity: float = 0.0

    def __post_init__(self):
        if not (self.viscosity > 0.0 and self.conductivity >= 0.0 and self.heat_capacity > 0.0
                and self.gamma >= 1.0 and self.bulk_viscosity >= 0.0):
            raise ValueError(f'thermoviscous fluid needs mu > 0, kappa >= 0, c_p > 0, gamma >= 1 and mu_B >= 0, got '
                             f'{self!r}')


@dataclass(frozen=True)
class DuctShape:
    """Cross-section of a narrow region: kind (DUCT_SHAPES), size [m] (slit gap h, tube radius a, rectangle side a)
    and side_b [m] (rectangle side b)."""
    kind: str
    size: float
    side_b: float = 0.0

    def __post_init__(self):
        if self.kind not in DUCT_SHAPES:
            raise ValueError(f"duct shape must be one of {', '.join(DUCT_SHAPES)}, got {self.kind!r}")
        if not self.size > 0.0 or (self.kind == 'rectangular' and not self.side_b > 0.0):
            raise ValueError(f'duct dimensions must be > 0 m, got {self.size!r} / {self.side_b!r}')


def _tan(w):
    """tan of complex w, stable for large |Im w| (-> +-j)."""
    w = np.asarray(w, dtype=np.complex128)
    x, y = 2.0 * w.real, 2.0 * w.imag
    big = np.abs(w.imag) > _LARGE_IMAGINARY
    y_safe = np.where(big, 0.0, y)
    denominator = np.cos(x) + np.cosh(y_safe)
    value = (np.sin(x) + 1j * np.sinh(y_safe)) / denominator
    return np.where(big, 1j * np.sign(w.imag), value)


def _slit_one_minus(z):
    """1 - tan(z / 2) / (z / 2) (series near 0)."""
    z = np.asarray(z, dtype=np.complex128)
    w = 0.5 * z
    small = np.abs(w) < _SMALL_ARGUMENT
    w_safe = np.where(small, 1.0, w)
    closed = 1.0 - _tan(w_safe) / w_safe
    series = -(z * z / 12.0 + z ** 4 / 120.0)
    return np.where(small, series, closed)


def _circular_one_minus(z):
    """1 - 2 J1(z) / (z J0(z)) (exponentially scaled Bessel ratio; series near 0)."""
    from scipy.special import jve
    z = np.asarray(z, dtype=np.complex128)
    small = np.abs(z) < 2.0 * _SMALL_ARGUMENT
    z_safe = np.where(small, 1.0, z)
    closed = 1.0 - 2.0 * jve(1, z_safe) / (z_safe * jve(0, z_safe))
    series = -(z * z / 8.0 + z ** 4 / 48.0)
    return np.where(small, series, closed)


def one_minus_field_function(shape, wavenumber):
    """1 - F(k) of a duct cross-section (module header) at complex wavenumber(s) k [1/m]."""
    k = np.asarray(wavenumber, dtype=np.complex128)
    if shape.kind == 'slit':
        return _slit_one_minus(k * shape.size)
    if shape.kind == 'circular':
        return _circular_one_minus(k * shape.size)
    # rectangle a x b: modes sin(m pi u / a) (m odd) of the a side, each a slit of gap b with q_m^2 = k^2 - (m pi /
    # a)^2: 1 - F = sum 8 / (pi^2 m^2) (k^2 / q_m^2) (1 - T(q_m b)), T the slit function
    m = 2.0 * np.arange(RECTANGLE_MODES) + 1.0
    k2 = k[..., None] ** 2
    q2 = k2 - (m * math.pi / shape.size) ** 2
    q = np.sqrt(q2)
    terms = (8.0 / (math.pi ** 2 * m * m)) * (k2 / q2) * _slit_one_minus(q * shape.side_b)
    return np.sum(terms, axis=-1)


def viscous_wavenumber(omega, rho, fluid):
    return np.sqrt(-1j * omega * np.asarray(rho, dtype=np.float64) / fluid.viscosity)


def thermal_wavenumber(omega, rho, fluid):
    if fluid.conductivity == 0.0:
        return None
    return np.sqrt(-1j * omega * np.asarray(rho, dtype=np.float64) * fluid.heat_capacity / fluid.conductivity)


def narrow_region_coefficients(omega, rho, speed, shape, fluid) -> tuple:
    """(1 / rho_eff, 1 / K_eff) complex at omega [rad/s] > 0 of a narrow region (module header) of density rho
    [kg/m^3] and sound speed c [m/s] (numbers or arrays)."""
    rho = np.asarray(rho, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    viscous = one_minus_field_function(shape, viscous_wavenumber(omega, rho, fluid))
    inverse_density = viscous / rho
    k_t = thermal_wavenumber(omega, rho, fluid)
    thermal = 0.0 if k_t is None else 1.0 - one_minus_field_function(shape, k_t)
    inverse_modulus = (1.0 + (fluid.gamma - 1.0) * thermal) / (rho * speed * speed)
    return inverse_density, inverse_modulus


def boundary_layer_coefficients(omega, rho, speed, fluid) -> tuple:
    """(tangential stiffness coefficient -1 / (rho lambda_v), mass coefficient -(gamma - 1) / (rho c^2 lambda_t)) of
    the boundary-layer wall term at omega [rad/s] (the mass term enters x omega^2, module header)."""
    rho = np.asarray(rho, dtype=np.float64)
    delta_v = np.sqrt(2.0 * fluid.viscosity / (omega * rho))
    stiffness = -delta_v * (1.0 - 1j) / (2.0 * rho)
    if fluid.conductivity == 0.0 or fluid.gamma == 1.0:
        return stiffness, np.zeros_like(stiffness)
    delta_t = np.sqrt(2.0 * fluid.conductivity / (omega * rho * fluid.heat_capacity))
    mass = -(fluid.gamma - 1.0) * delta_t * (1.0 - 1j) / (2.0 * rho * np.asarray(speed, dtype=np.float64) ** 2)
    return stiffness, mass


def sound_diffusivity(rho, fluid):
    """D = ((4 / 3) mu + mu_B) / rho + (gamma - 1) kappa / (rho c_p) [m^2/s]."""
    rho = np.asarray(rho, dtype=np.float64)
    return ((4.0 / 3.0) * fluid.viscosity + fluid.bulk_viscosity) / rho + (
        (fluid.gamma - 1.0) * fluid.conductivity / (rho * fluid.heat_capacity))


def attenuation_inverse_modulus(omega, rho, speed, fluid):
    """1 / K_eff = 1 / (rho (c^2 + j omega D)) of classical attenuation."""
    speed = np.asarray(speed, dtype=np.float64)
    return 1.0 / (np.asarray(rho, dtype=np.float64) * (speed * speed + 1j * omega * sound_diffusivity(rho, fluid)))


# ---- runtime records (definition callbacks -> AcousticHarmonicBase) ----
@dataclass(frozen=True, eq=False)
class NarrowRegion:
    """Elements (bool per mesh element) of a narrow_region feature, its duct shape and fluid."""
    elements: np.ndarray
    shape: DuctShape
    fluid: FluidProperties


@dataclass(frozen=True, eq=False)
class BoundaryLayer:
    """Mesh entities (2D edges, 3D faces) of a thermoviscous_boundary_layer wall and its fluid."""
    entities: np.ndarray
    fluid: FluidProperties


@dataclass(frozen=True, eq=False)
class FluidAttenuation:
    """Elements (bool per mesh element) of a fluid_attenuation feature and its fluid."""
    elements: np.ndarray
    fluid: FluidProperties


def _groups(rho, speed, members):
    """[(bool mask over members' index space, rho, c)] per distinct (rho, c) pair of the members."""
    indices = np.flatnonzero(members)
    if not indices.size:
        return []
    pairs = np.column_stack([rho[indices], speed[indices]])
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    groups = []
    for index, (group_rho, group_speed) in enumerate(unique):
        mask = np.zeros(members.size, dtype=bool)
        mask[indices[inverse == index]] = True
        groups.append((mask, float(group_rho), float(group_speed)))
    return groups


class LossOperators:
    """Per-frequency loss terms sum_k c_k(omega) X_k: full-numbering CSRs X_k (products with full vectors: background
    sources) and their system restriction on one shared pattern (frequency_terms: values combined per frequency, no
    COO round trip). terms: [(full CSR, coefficient(omega) -> complex, label)]; velocity: [(bool per element,
    f(omega) -> complex per member element)] scaling j grad p / (omega rho) to the cross-section mean velocity."""

    def __init__(self, terms, global_ids, velocity=()):
        from scipy.sparse import csr_matrix
        if not terms:
            raise ValueError('LossOperators needs at least one term')
        self.labels = tuple(label for _, _, label in terms)
        self._coefficients = tuple(coefficient for _, coefficient, _ in terms)
        self._full = tuple(matrix.tocsr() for matrix, _, _ in terms)
        ids = np.asarray(global_ids, dtype=np.int64)
        restricted = [matrix[ids][:, ids].tocsr() for matrix in self._full]
        zeros = [matrix * 0.0 for matrix in restricted]
        aligned = [pattern_sum([matrix if index == other else zeros[other] for other in range(len(restricted))])
                   for index, matrix in enumerate(restricted)]
        pattern = aligned[0]
        self._indices, self._indptr, self._shape = pattern.indices.copy(), pattern.indptr.copy(), pattern.shape
        self._values = tuple(np.asarray(matrix.data) for matrix in aligned)
        self._velocity = tuple(velocity)
        self._csr = csr_matrix
        self.n_terms = len(restricted)
        self.stored_entries = int(sum(matrix.nnz for matrix in self._full) + pattern.nnz * len(aligned))

    def coefficients(self, omega) -> list:
        return [complex(coefficient(float(omega))) for coefficient in self._coefficients]

    def system_matrix(self, omega):
        """Complex CSR sum_k c_k X_k on the system numbering (one pattern for every omega)."""
        data = np.zeros(self._indices.size, dtype=np.complex128)
        for coefficient, values in zip(self.coefficients(omega), self._values):
            data += coefficient * values
        return self._csr((data, self._indices, self._indptr), shape=self._shape)

    def system_terms(self) -> list:
        """[(CSR X_k on the system numbering, coefficient(omega))]."""
        return [(self._csr((values, self._indices, self._indptr), shape=self._shape), coefficient)
                for values, coefficient in zip(self._values, self._coefficients)]

    def full_product(self, omega, vector) -> np.ndarray:
        """sum_k c_k X_k vector on the full numbering."""
        vector = np.asarray(vector)
        result = np.zeros(vector.shape, dtype=np.complex128)
        for coefficient, matrix in zip(self.coefficients(omega), self._full):
            result += coefficient * (matrix @ vector)
        return result

    def velocity_scale(self, omega, n_elements):
        """Complex per-element factor of the displayed velocity (1 outside narrow regions), None without one."""
        if not self._velocity:
            return None
        scale = np.ones(int(n_elements), dtype=np.complex128)
        for members, factor in self._velocity:
            scale[members] = factor(float(omega))
        return scale


def loss_terms(physics, regions, layers, attenuations, rho, speed, active, window) -> tuple:
    """([(full CSR, coefficient(omega), label)], velocity scales) of the loss features of an AcousticHarmonicBase
    physics (its _loss_stiffness / _loss_mass / _wall_stiffness / _wall_mass full-numbering operators), grouped per
    distinct (rho, c) of the members (fluid window elements only: a PML continues lossless)."""
    terms, velocity = [], []
    fluid = active & window
    for index, region in enumerate(regions):
        members = region.elements & fluid
        if not members.any():
            raise ValueError(f'{physics._label()}: narrow region {index + 1} selects no fluid window element')
        for mask, group_rho, group_speed in _groups(rho, speed, members):
            def coefficients(omega, r=group_rho, c=group_speed, region=region):
                return narrow_region_coefficients(omega, r, c, region.shape, region.fluid)
            stiffness = physics._loss_stiffness(mask)
            mass = physics._loss_mass(mask)
            terms.append((stiffness, lambda omega, f=coefficients, r=group_rho: complex(f(omega)[0]) - 1.0 / r,
                          f'narrow region {index + 1} density'))
            terms.append((mass, lambda omega, f=coefficients, r=group_rho, c=group_speed:
                          -omega * omega * (complex(f(omega)[1]) - 1.0 / (r * c * c)),
                          f'narrow region {index + 1} compressibility'))
            velocity.append((mask, lambda omega, f=coefficients, r=group_rho: r * complex(f(omega)[0])))
    for index, attenuation in enumerate(attenuations):
        members = attenuation.elements & fluid
        if not members.any():
            raise ValueError(f'{physics._label()}: fluid attenuation {index + 1} selects no fluid window element')
        for mask, group_rho, group_speed in _groups(rho, speed, members):
            mass = physics._loss_mass(mask)
            terms.append((mass, lambda omega, r=group_rho, c=group_speed, fluid=attenuation.fluid:
                          -omega * omega * (complex(attenuation_inverse_modulus(omega, r, c, fluid)) - 1.0 / (r * c * c)),
                          f'fluid attenuation {index + 1}'))
    for index, layer in enumerate(layers):
        # pieces with a rigid obstacle or nothing on both sides (an obstacle standing on the floor or on another one)
        # are no wall of the fluid: dropped; pieces inside a PML still raise
        walls = layer.entities[np.logical_or(*side_members(physics._entity_pairs(layer.entities), active))]
        if not walls.size:
            raise ValueError(f'{physics._label()}: thermoviscous boundary layer {index + 1} touches no fluid element')
        adjacent = physics._wall_elements(walls)
        if np.any(adjacent < 0):
            raise ValueError(f'{physics._label()}: thermoviscous boundary layer {index + 1}: '
                             f'{int(np.sum(adjacent < 0))} wall entities touch no fluid window element')
        entity_rho, entity_speed = rho[adjacent], speed[adjacent]
        for mask, group_rho, group_speed in _groups(entity_rho, entity_speed, np.ones(adjacent.size, dtype=bool)):
            entities = walls[mask]
            terms.append((physics._wall_stiffness(entities),
                          lambda omega, r=group_rho, c=group_speed, fluid=layer.fluid:
                          complex(boundary_layer_coefficients(omega, r, c, fluid)[0]),
                          f'boundary layer {index + 1} viscous'))
            if layer.fluid.conductivity > 0.0 and layer.fluid.gamma > 1.0:
                terms.append((physics._wall_mass(entities),
                              lambda omega, r=group_rho, c=group_speed, fluid=layer.fluid:
                              omega * omega * complex(boundary_layer_coefficients(omega, r, c, fluid)[1]),
                              f'boundary layer {index + 1} thermal'))
    return terms, velocity
