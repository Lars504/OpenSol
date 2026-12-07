"""Material models of the nonlinear solid (nonlinear_solid.py), vectorised over quadrature points on the host (numpy):
the reduced deformation gradient F = (F_xx, F_xy, F_yx, F_yy, F_zz) of the 2D solid (planar plane strain: F_zz = 1;
axisymmetric (r, z): F_zz = 1 + u_r / R, the hoop stretch) -> the first Piola-Kirchhoff stress in the same five
components and its consistent tangent A_ab = dP_a / dF_b (5 x 5), plus the trial history the caller commits after a
converged step.

Models: linear_elastic (small strain, P = sigma(eps)), neo_hookean (compressible, P = mu (F - F^-T) + lambda ln J
F^-T), mooney_rivlin (decoupled, W = C10 (I1b - 3) + C01 (I2b - 3) + kappa / 2 (J - 1)^2), j2_plasticity (small
strain, von Mises with linear isotropic and kinematic hardening: radial return, consistent tangent), norton_creep /
garofalo_creep (small strain, deviatoric creep rate A q^n / A sinh(q / sigma_ref)^n: backward Euler, consistent
tangent). Small-strain models are geometrically linear (eps = sym grad u, P := sigma); the hyperelastic ones are total
Lagrangian at any strain, their tangent by complex-step differentiation of the analytic P(F) (one complex evaluation
per component: exact to round-off)."""
# Small-strain kinematics: eps = sym(F - I) with eps_zz = F_zz - 1 (0 in plane strain, u_r / R hoop), eps_xz = eps_yz
# = 0, so sigma is the 3D state (plane strain sigma_zz from the model). Tangents C_iJkL at the five index pairs (C has
# minor symmetry, so dP / dH = C). J2 (Simo-Hughes box 3.1): xi = s_trial - beta, f = |xi| - sqrt(2/3) (sigma_y + H_i
# alpha); dgamma = f / (2 G + 2/3 (H_i + H_k)); C = K 1 (x) 1 + 2 G theta I_dev - 2 G theta_bar n (x) n, theta = 1 - 2 G
# dgamma / |xi|, theta_bar = 1 / (1 + (H_i + H_k) / (3 G)) - (1 - theta). Creep: q_trial = sqrt(3/2) |s_trial|, the
# equivalent creep increment d solves d = dt f(q_trial - 3 G d) (scalar Newton from 0: r is concave and increasing, so
# the iterates rise monotonically to the root); s = (q / q_trial) s_trial; C = K 1 (x) 1 + 2 G theta I_dev + 2 G 3 G
# (d / q_trial - c) n (x) n, theta = q / q_trial, c = dt f' / (1 + 3 G dt f').
import math

import numpy as np

REDUCED = 5   # F_xx, F_xy, F_yx, F_yy, F_zz
PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2))
MODELS = ('linear_elastic', 'neo_hookean', 'mooney_rivlin', 'j2_plasticity', 'norton_creep', 'garofalo_creep')
HYPERELASTIC = ('neo_hookean', 'mooney_rivlin')
CREEP = ('norton_creep', 'garofalo_creep')
SMALL_STRAIN = ('linear_elastic', 'j2_plasticity') + CREEP
COMPLEX_STEP = 1e-30
CREEP_TOLERANCE = 1e-12      # relative residual of the scalar creep Newton (on the increment)
CREEP_MAX_ITERATIONS = 60
_IDENTITY = np.array([1.0, 0.0, 0.0, 1.0, 1.0])
# 1 (x) 1 and I_dev at the five pairs
_DELTA = np.array([1.0 if i == j else 0.0 for i, j in PAIRS])
_ONE_ONE = np.outer(_DELTA, _DELTA)
_SYMMETRIC_IDENTITY = np.array([[0.5 * ((i == k) * (j == l) + (i == l) * (j == k)) for k, l in PAIRS]
                                for i, j in PAIRS])
_DEVIATORIC = _SYMMETRIC_IDENTITY - _ONE_ONE / 3.0


def lame(youngs_modulus, poisson_ratio) -> tuple:
    """(bulk K, shear G) of E, nu (arrays or numbers)."""
    youngs_modulus = np.asarray(youngs_modulus, dtype=np.float64)
    poisson_ratio = np.asarray(poisson_ratio, dtype=np.float64)
    return youngs_modulus / (3.0 * (1.0 - 2.0 * poisson_ratio)), youngs_modulus / (2.0 * (1.0 + poisson_ratio))


def small_strain(deformation) -> np.ndarray:
    """(N, 3, 3) eps = sym(F - I) of reduced F (N, 5) (eps_zz = F_zz - 1, no xz / yz parts)."""
    strain = np.zeros((len(deformation), 3, 3))
    strain[:, 0, 0] = deformation[:, 0] - 1.0
    strain[:, 1, 1] = deformation[:, 3] - 1.0
    strain[:, 2, 2] = deformation[:, 4] - 1.0
    strain[:, 0, 1] = strain[:, 1, 0] = 0.5 * (deformation[:, 1] + deformation[:, 2])
    return strain


def _pairs(tensor) -> np.ndarray:
    """(N, 5) entries of (N, 3, 3) tensors at PAIRS."""
    return np.stack([tensor[:, i, j] for i, j in PAIRS], axis=1)


def _deviator(tensor) -> np.ndarray:
    trace = np.trace(tensor, axis1=1, axis2=2)
    return tensor - trace[:, None, None] / 3.0 * np.eye(3)


def _norm(tensor) -> np.ndarray:
    return np.sqrt(np.einsum('nij,nij->n', tensor, tensor))


def _elastic_tangent(bulk, shear, count) -> np.ndarray:
    """(N, 5, 5) C = K 1 (x) 1 + 2 G I_dev at the pairs."""
    return (np.broadcast_to(bulk, count)[:, None, None] * _ONE_ONE
            + 2.0 * np.broadcast_to(shear, count)[:, None, None] * _DEVIATORIC)


class Parameters:
    """Per-point material parameters (arrays (N,) or numbers): youngs_modulus, poisson_ratio and the model's own
    (yield_stress, isotropic_hardening, kinematic_hardening; c10, c01, bulk_modulus; creep_coefficient,
    creep_exponent, creep_reference_stress)."""

    def __init__(self, **values):
        self.__dict__.update(values)


def initial_history(model, count) -> dict:
    """Committed history of `count` points at rest: plastic / creep strain (N, 3, 3), equivalent plastic / creep
    strain (N,), back stress (N, 3, 3) (only what the model keeps)."""
    if model == 'j2_plasticity':
        return {'plastic_strain': np.zeros((count, 3, 3)), 'equivalent_plastic_strain': np.zeros(count),
                'back_stress': np.zeros((count, 3, 3))}
    if model in CREEP:
        return {'creep_strain': np.zeros((count, 3, 3)), 'equivalent_creep_strain': np.zeros(count)}
    return {}


def evaluate(model, deformation, parameters, history, time_step) -> tuple:
    """(P (N, 5), A (N, 5, 5), trial history, Cauchy stress (N, 3, 3)) of `model` at reduced F (N, 5) from the
    committed history; time_step [s] (creep: 0 = no creep, the elastic response)."""
    if model not in MODELS:
        raise ValueError(f"material model must be one of {', '.join(MODELS)}, got {model!r}")
    if model in HYPERELASTIC:
        stress_function = _neo_hookean if model == 'neo_hookean' else _mooney_rivlin
        first, tangent = _complex_step(stress_function, deformation, parameters)
        return first, tangent, {}, _cauchy(deformation, first)
    strain = small_strain(deformation)
    bulk, shear = _small_strain_moduli(model, parameters)
    if model == 'linear_elastic':
        stress = (np.broadcast_to(bulk, len(strain))[:, None, None] * np.trace(strain, axis1=1, axis2=2)[:, None, None]
                  * np.eye(3) + 2.0 * np.broadcast_to(shear, len(strain))[:, None, None] * _deviator(strain))
        return _pairs(stress), _elastic_tangent(bulk, shear, len(strain)), {}, stress
    if model == 'j2_plasticity':
        return _j2_return(strain, bulk, shear, parameters, history)
    return _creep_return(model, strain, bulk, shear, parameters, history, time_step)


def _small_strain_moduli(model, parameters) -> tuple:
    return lame(parameters.youngs_modulus, parameters.poisson_ratio)


# ---- hyperelastic models (block form: in-plane 2 x 2 and the zz stretch; complex-safe) ----
def _blocks(deformation):
    """(F2 (N, 2, 2), F_zz (N,), J2 = det F2, F2^-1 (N, 2, 2))."""
    planar = deformation[:, :4].reshape(-1, 2, 2)
    determinant = planar[:, 0, 0] * planar[:, 1, 1] - planar[:, 0, 1] * planar[:, 1, 0]
    inverse = np.empty_like(planar)
    inverse[:, 0, 0] = planar[:, 1, 1] / determinant
    inverse[:, 1, 1] = planar[:, 0, 0] / determinant
    inverse[:, 0, 1] = -planar[:, 0, 1] / determinant
    inverse[:, 1, 0] = -planar[:, 1, 0] / determinant
    return planar, deformation[:, 4], determinant, inverse


def _reduced(planar, zz) -> np.ndarray:
    return np.concatenate([planar.reshape(-1, 4), zz[:, None]], axis=1)


def _neo_hookean(deformation, parameters):
    """P of the compressible neo-Hookean solid, mu = G, lambda = K - 2 G / 3 of E, nu."""
    bulk, shear = lame(parameters.youngs_modulus, parameters.poisson_ratio)
    lam = bulk - 2.0 * shear / 3.0
    planar, zz, determinant, inverse = _blocks(deformation)
    volume = determinant * zz
    if np.any(np.real(volume) <= 0.0):
        raise FloatingPointError('neo_hookean: J <= 0 (an element inverted); use more load steps or a finer mesh')
    log_volume = np.log(volume)
    inverse_t = np.swapaxes(inverse, 1, 2)
    shear, lam = np.asarray(shear), np.asarray(lam)
    shear_p = shear[:, None, None] if shear.ndim else shear
    lam_p = lam[:, None, None] if lam.ndim else lam
    planar_stress = shear_p * (planar - inverse_t) + lam_p * log_volume[:, None, None] * inverse_t
    zz_stress = shear * (zz - 1.0 / zz) + lam * log_volume / zz
    return _reduced(planar_stress, zz_stress)


def _mooney_rivlin(deformation, parameters):
    """P = F S of the decoupled Mooney-Rivlin solid (C10, C01 [Pa], bulk_modulus kappa [Pa])."""
    c10, c01, kappa = (np.asarray(value) for value in (parameters.c10, parameters.c01, parameters.bulk_modulus))
    planar, zz, determinant, _ = _blocks(deformation)
    volume = determinant * zz
    if np.any(np.real(volume) <= 0.0):
        raise FloatingPointError('mooney_rivlin: J <= 0 (an element inverted); use more load steps or a finer mesh')
    right = np.swapaxes(planar, 1, 2) @ planar   # C2 = F2^T F2
    right_zz = zz * zz
    c_det = right[:, 0, 0] * right[:, 1, 1] - right[:, 0, 1] * right[:, 1, 0]
    right_inverse = np.empty_like(right)
    right_inverse[:, 0, 0] = right[:, 1, 1] / c_det
    right_inverse[:, 1, 1] = right[:, 0, 0] / c_det
    right_inverse[:, 0, 1] = -right[:, 0, 1] / c_det
    right_inverse[:, 1, 0] = -right[:, 1, 0] / c_det
    inverse_zz = 1.0 / right_zz
    first_invariant = right[:, 0, 0] + right[:, 1, 1] + right_zz
    square_trace = np.einsum('nij,nji->n', right, right) + right_zz * right_zz
    second_invariant = 0.5 * (first_invariant * first_invariant - square_trace)
    j23, j43 = volume ** (-2.0 / 3.0), volume ** (-4.0 / 3.0)
    eye = np.eye(2)

    def column(value):
        return value[:, None, None] if np.ndim(value) else value

    planar_s = (2.0 * column(c10 * j23) * (eye - column(first_invariant / 3.0) * right_inverse)
                + 2.0 * column(c01 * j43) * (column(first_invariant) * eye - right
                                             - column(2.0 / 3.0 * second_invariant) * right_inverse)
                + column(kappa * (volume - 1.0) * volume) * right_inverse)
    zz_s = (2.0 * c10 * j23 * (1.0 - first_invariant / 3.0 * inverse_zz)
            + 2.0 * c01 * j43 * (first_invariant - right_zz - 2.0 / 3.0 * second_invariant * inverse_zz)
            + kappa * (volume - 1.0) * volume * inverse_zz)
    return _reduced(planar @ planar_s, zz * zz_s)


def _complex_step(stress_function, deformation, parameters) -> tuple:
    """(P (N, 5), A (N, 5, 5)) with A[:, a, b] = Im P(F + i h e_b)_a / h."""
    first = np.real(stress_function(deformation, parameters))
    tangent = np.empty((len(deformation), REDUCED, REDUCED))
    for column in range(REDUCED):
        perturbed = deformation.astype(np.complex128)
        perturbed[:, column] += 1j * COMPLEX_STEP
        tangent[:, :, column] = np.imag(stress_function(perturbed, parameters)) / COMPLEX_STEP
    return first, tangent


def _cauchy(deformation, first) -> np.ndarray:
    """(N, 3, 3) sigma = P F^T / J of reduced P and F."""
    planar, zz, determinant, _ = _blocks(deformation)
    volume = determinant * zz
    stress = np.zeros((len(deformation), 3, 3))
    stress[:, :2, :2] = first[:, :4].reshape(-1, 2, 2) @ np.swapaxes(planar, 1, 2) / volume[:, None, None]
    stress[:, 2, 2] = first[:, 4] * zz / volume
    return stress


# ---- J2 plasticity (small strain) ----
def _j2_return(strain, bulk, shear, parameters, history) -> tuple:
    count = len(strain)
    bulk = np.broadcast_to(np.asarray(bulk, dtype=np.float64), count)
    shear = np.broadcast_to(np.asarray(shear, dtype=np.float64), count)
    yield_stress = np.broadcast_to(np.asarray(parameters.yield_stress, dtype=np.float64), count)
    isotropic = np.broadcast_to(np.asarray(parameters.isotropic_hardening, dtype=np.float64), count)
    kinematic = np.broadcast_to(np.asarray(parameters.kinematic_hardening, dtype=np.float64), count)
    plastic = history['plastic_strain']
    alpha = history['equivalent_plastic_strain']
    back = history['back_stress']
    elastic = strain - plastic
    volumetric = np.trace(elastic, axis1=1, axis2=2)
    trial_deviator = 2.0 * shear[:, None, None] * _deviator(elastic)
    relative = trial_deviator - back
    relative_norm = _norm(relative)
    radius = math.sqrt(2.0 / 3.0) * (yield_stress + isotropic * alpha)
    overstress = relative_norm - radius
    yielding = overstress > 1e-12 * yield_stress
    hardening = isotropic + kinematic
    increment = np.where(yielding, overstress / (2.0 * shear + 2.0 / 3.0 * hardening), 0.0)
    safe_norm = np.where(relative_norm > 0.0, relative_norm, 1.0)
    direction = relative / safe_norm[:, None, None]
    deviator = trial_deviator - (2.0 * shear * increment)[:, None, None] * direction
    stress = bulk[:, None, None] * volumetric[:, None, None] * np.eye(3) + deviator
    trial = {'plastic_strain': plastic + increment[:, None, None] * direction,
             'equivalent_plastic_strain': alpha + math.sqrt(2.0 / 3.0) * increment,
             'back_stress': back + (2.0 / 3.0 * kinematic * increment)[:, None, None] * direction}
    theta = np.where(yielding, 1.0 - 2.0 * shear * increment / safe_norm, 1.0)
    theta_bar = np.where(yielding, 1.0 / (1.0 + hardening / (3.0 * shear)) - (1.0 - theta), 0.0)
    direction_pairs = _pairs(direction)
    tangent = (bulk[:, None, None] * _ONE_ONE + (2.0 * shear * theta)[:, None, None] * _DEVIATORIC
               - (2.0 * shear * theta_bar)[:, None, None] * direction_pairs[:, :, None] * direction_pairs[:, None, :])
    return _pairs(stress), tangent, trial, stress


# ---- creep (small strain, backward Euler) ----
def creep_rate(model, stress, parameters) -> tuple:
    """(rate f(q), df / dq) of the equivalent creep strain at von Mises stress q [Pa] (arrays; creep_exponent >= 1,
    validated: at q = 0 the slope is A for n = 1, else 0)."""
    coefficient = np.asarray(parameters.creep_coefficient, dtype=np.float64)
    exponent = np.asarray(parameters.creep_exponent, dtype=np.float64)
    stress = np.maximum(stress, 0.0)
    if model == 'norton_creep':
        base, scale, growth = stress, 1.0, 1.0
    else:
        reference = np.asarray(parameters.creep_reference_stress, dtype=np.float64)
        base, scale, growth = np.sinh(stress / reference), 1.0 / reference, np.cosh(stress / reference)
    at_zero = np.where(exponent == 1.0, 1.0, 0.0)
    power = np.where(base > 0.0, np.maximum(base, 1e-300) ** (exponent - 1.0), at_zero)
    return coefficient * base ** exponent, coefficient * exponent * power * growth * scale


def _creep_return(model, strain, bulk, shear, parameters, history, time_step) -> tuple:
    count = len(strain)
    bulk = np.broadcast_to(np.asarray(bulk, dtype=np.float64), count)
    shear = np.broadcast_to(np.asarray(shear, dtype=np.float64), count)
    creep = history['creep_strain']
    equivalent = history['equivalent_creep_strain']
    elastic = strain - creep
    volumetric = np.trace(elastic, axis1=1, axis2=2)
    trial_deviator = 2.0 * shear[:, None, None] * _deviator(elastic)
    trial_norm = _norm(trial_deviator)
    trial_stress = math.sqrt(1.5) * trial_norm
    increment = np.zeros(count)
    slope_term = np.zeros(count)
    active = (trial_stress > 0.0) & (time_step > 0.0)
    if np.any(active):
        q_trial = trial_stress[active]
        g = shear[active]
        params = Parameters(**{name: _restricted(getattr(parameters, name, None), active, count)
                               for name in ('creep_coefficient', 'creep_exponent', 'creep_reference_stress')})
        step = np.zeros(q_trial.size)
        limit = q_trial / (3.0 * g)
        converged = False
        for _ in range(CREEP_MAX_ITERATIONS):
            rate, slope = creep_rate(model, q_trial - 3.0 * g * step, params)
            residual = step - time_step * rate
            derivative = 1.0 + 3.0 * g * time_step * slope
            change = -residual / derivative
            step = np.minimum(step + change, limit)
            if np.all(np.abs(change) <= CREEP_TOLERANCE * np.maximum(step, 1e-300) + 1e-300):
                converged = True
                break
        if not converged:
            raise FloatingPointError(f'{model}: the backward-Euler creep increment did not converge in '
                                     f'{CREEP_MAX_ITERATIONS} iterations (time step too large for the creep rate)')
        _, slope = creep_rate(model, q_trial - 3.0 * g * step, params)
        increment[active] = step
        slope_term[active] = time_step * slope / (1.0 + 3.0 * g * time_step * slope)
    safe_norm = np.where(trial_norm > 0.0, trial_norm, 1.0)
    direction = trial_deviator / safe_norm[:, None, None]
    safe_stress = np.where(trial_stress > 0.0, trial_stress, 1.0)
    theta = np.where(active, 1.0 - 3.0 * shear * increment / safe_stress, 1.0)
    deviator = theta[:, None, None] * trial_deviator
    stress = bulk[:, None, None] * volumetric[:, None, None] * np.eye(3) + deviator
    flow = 1.5 * trial_deviator / safe_stress[:, None, None]   # 3/2 s / q
    trial = {'creep_strain': creep + increment[:, None, None] * flow,
             'equivalent_creep_strain': equivalent + increment}
    extra = np.where(active, 3.0 * shear * (increment / safe_stress - slope_term), 0.0)
    direction_pairs = _pairs(direction)
    tangent = (bulk[:, None, None] * _ONE_ONE + (2.0 * shear * theta)[:, None, None] * _DEVIATORIC
               + (2.0 * shear * extra)[:, None, None] * direction_pairs[:, :, None] * direction_pairs[:, None, :])
    return _pairs(stress), tangent, trial, stress


def _restricted(value, mask, count):
    """value at the masked points (an array of `count` values) or the number itself (None stays None)."""
    if value is None or np.ndim(value) == 0:
        return value
    return np.broadcast_to(np.asarray(value, dtype=np.float64), count)[mask]


def von_mises(stress) -> np.ndarray:
    """(N,) sqrt(3/2) |dev sigma| of (N, 3, 3) stresses."""
    return math.sqrt(1.5) * _norm(_deviator(stress))
