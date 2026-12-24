"""Material models of the nonlinear solid (nonlinear_solid.py, nonlinear_solid3d.py), vectorised over quadrature points
on the host (numpy): the deformation gradient in one of two layouts, the reduced F = (F_xx, F_xy, F_yx, F_yy, F_zz) of
the 2D solid (planar plane strain: F_zz = 1; axisymmetric (r, z): F_zz = 1 + u_r / R, the hoop stretch) or the full F
of the 3D solid (9 rows, F_iJ at 3 i + J) -> the first Piola-Kirchhoff stress in the same components and its consistent
tangent A_ab = dP_a / dF_b (5 x 5 / 9 x 9), plus the trial history the caller commits after a converged step. The
layout is chosen by the number of columns of F.

Models: linear_elastic (small strain, P = sigma(eps)), neo_hookean (compressible, P = mu (F - F^-T) + lambda ln J
F^-T), mooney_rivlin (decoupled, W = C10 (I1b - 3) + C01 (I2b - 3) + kappa / 2 (J - 1)^2), j2_plasticity (small
strain, von Mises with linear isotropic and kinematic hardening: radial return, consistent tangent), norton_creep /
garofalo_creep (small strain, deviatoric creep rate A q^n / A sinh(q / sigma_ref)^n: backward Euler, consistent
tangent), anand (small strain, viscoplastic flow with an evolving deformation resistance and a rate that follows the
absolute temperature: backward Euler, consistent tangent), chaboche_plasticity (small strain, von Mises with linear +
Voce isotropic hardening and up to three Armstrong-Frederick back stresses: backward Euler, symmetrised tangent); the
equations of the last two: inelastic_laws.py; viscoelastic (small strain, generalised Maxwell solid with temperature
shift and cure: exact update of a linear strain path; viscoelastic_laws.py). Small-strain models are geometrically
linear (eps = sym grad u, P := sigma); the hyperelastic ones are total Lagrangian at any strain, their tangent by
complex-step differentiation of the analytic P(F) (one complex evaluation per component: exact to round-off). LAWS
holds one Law per model (its constants, history arrays, response function); material_points.py assigns laws to points
and adds thermal strain and temperature-dependent constants. Every law is isotropic; linear_elastic alone also takes an
anisotropic C (Parameters.stiffness: anisotropic_elasticity.PointStiffness)."""
# Small-strain kinematics: eps = sym(F - I) with eps_zz = F_zz - 1 (0 in plane strain, u_r / R hoop), eps_xz = eps_yz
# = 0, so sigma is the 3D state (plane strain sigma_zz from the model). Tangents C_iJkL at the five index pairs (C has
# minor symmetry, so dP / dH = C). J2 (Simo-Hughes box 3.1): xi = s_trial - beta, f = |xi| - sqrt(2/3) (sigma_y + H_i
# alpha); dgamma = f / (2 G + 2/3 (H_i + H_k)); C = K 1 (x) 1 + 2 G theta I_dev - 2 G theta_bar n (x) n, theta = 1 - 2 G
# dgamma / |xi|, theta_bar = 1 / (1 + (H_i + H_k) / (3 G)) - (1 - theta). Creep: q_trial = sqrt(3/2) |s_trial|, the
# equivalent creep increment d solves d = dt f(q_trial - 3 G d) (scalar Newton from 0: r is concave and increasing, so
# the iterates rise monotonically to the root); s = (q / q_trial) s_trial; C = K 1 (x) 1 + 2 G theta I_dev + 2 G 3 G
# (d / q_trial - c) n (x) n, theta = q / q_trial, c = dd / dq_trial = dt f' / (1 + 3 G dt f'); Anand shares all of it
# with its own d and c (_radial_flow). A trial stress many times the stress scale of the law (the iterations of a long
# step, constants of real solders) is beyond that Newton iteration: inelastic_laws.creep_increments solves it in ln d.
# Inelastic work per volume (history inelastic_work, int sigma : d eps_in): J2 adds (sigma_y + H_i (alpha + d alpha /
# 2)) d alpha + (beta_0 + beta_1) / 2 : d eps_p, exact along a radial path whatever elastic part the step starts with
# (with kinematic hardening it is the plastic work, stored part included, not the heat); creep adds q d, the stress at
# the end of the step (first order in dt, as the step itself).
# Constants that depend on temperature (Parameters.varying): the point's end-of-step values. sigma_y and H_i then need
# nothing else; the back stress is a state only through the plastic strain (Prager: beta = 2/3 H_k eps_p), so a varying
# H_k recomputes it from eps_p (kept incrementally, a closed temperature cycle would leave a spurious back stress).
# E and nu may vary alike (ELASTIC_FACTORS): the histories hold inelastic STRAINS, never the stress, and every response
# forms sigma = C(T) : (eps - eps_in) of the end-of-step moduli, not an increment C : d eps, so heating a held elastic
# body and cooling it back leaves no stress. A new law that keeps stresses (viscoelastic) must not take these factors.
# A new law: a response function (deformation, parameters, history, step) -> (P, A, trial history, Cauchy) with a
# SYMMETRIC consistent tangent, FloatingPointError on a local failure (a step cut), a LAWS entry, and its Params in
# definition_material_laws (LAW_CONSTANT_PARAMS, law_constants). deformation is already free of thermal strain,
# step a LawStep. `equivalent` names the history array of its accumulated equivalent inelastic strain and it keeps
# 'inelastic_work'. Constants that are no plain numbers come from Law.convert, history arrays whose size or start value
# follows the constants from Law.start; what depends on the step and the committed history alone may be kept in
# LawStep.cache, keyed by the identity of that history.
import math
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import Callable

import numpy as np

from . import viscoelastic_laws

REDUCED = 5   # F_xx, F_xy, F_yx, F_yy, F_zz
FULL = 9      # F_iJ at 3 i + J (3D)
PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2))
FULL_PAIRS = tuple((i, j) for i in range(3) for j in range(3))
COMPLEX_STEP = 1e-30
COMPLEX_STEP_POINTS = 65_536   # points per slice of the 3D complex-step tangent (9 complex evaluations per slice)
CREEP_TOLERANCE = 1e-12      # relative residual of the scalar creep Newton (on the increment)
CREEP_MAX_ITERATIONS = 60
SOFTENING_CONSEQUENCE = ('the softening law is used as given: where H_iso + H_kin is negative the plastic strain '
                         'localises in a band one element wide, so the load after the peak and the strains depend on '
                         'the mesh; the solve stops where the yield stress is used up or Newton finds no equilibrium '
                         '(follow the softening branch with prescribed displacements)')
# constant -> temperature factor of the elastic constants, taken by every law that gives its stress in total form
ELASTIC_FACTORS = MappingProxyType({'youngs_modulus': 'youngs_modulus_factor',
                                    'poisson_ratio': 'poisson_ratio_factor'})
MOONEY_CONSEQUENCE = ('the energy is used as given (small-strain shear modulus 2 (c10 + c01)): with a negative '
                      'constant it is not polyconvex, so at large strain the material can soften and turn unstable and '
                      'the solution may be one of several; trust it only within the strain range of the fit')


class _Layout:
    """Index pairs of one F layout, the identity row (F = I), 1 (x) 1 and I_dev = I_sym - 1 (x) 1 / 3 at the pairs."""

    def __init__(self, pairs):
        self.pairs = pairs
        self.size = len(pairs)
        self.identity = np.array([1.0 if i == j else 0.0 for i, j in pairs])
        self.identity.flags.writeable = False
        self.one_one = np.outer(self.identity, self.identity)
        symmetric = np.array([[0.5 * ((i == k) * (j == l) + (i == l) * (j == k)) for k, l in pairs] for i, j in pairs])
        self.deviatoric = symmetric - self.one_one / 3.0
        self.rows = np.array([i for i, _ in pairs])
        self.columns = np.array([j for _, j in pairs])
        self.diagonal = np.flatnonzero(self.identity)   # xx, yy, zz


_LAYOUTS = {REDUCED: _Layout(PAIRS), FULL: _Layout(FULL_PAIRS)}


def _layout(deformation) -> _Layout:
    """The layout of F rows (N, 5) or (N, 9); ValueError for any other shape."""
    layout = _LAYOUTS.get(np.shape(deformation)[1]) if np.ndim(deformation) == 2 else None
    if layout is None:
        raise ValueError(f'deformation gradients must be (N, {REDUCED}) or (N, {FULL}) rows, got shape '
                         f'{np.shape(deformation)}')
    return layout


def identity(size, count) -> np.ndarray:
    """(count, size) rows of F = I in the layout of `size` columns (REDUCED or FULL)."""
    if size not in _LAYOUTS:
        raise ValueError(f'identity: the layout size must be {REDUCED} or {FULL}, got {size!r}')
    return np.tile(_LAYOUTS[size].identity, (int(count), 1))


def lame(youngs_modulus, poisson_ratio) -> tuple:
    """(bulk K, shear G) of E, nu (arrays or numbers)."""
    youngs_modulus = np.asarray(youngs_modulus, dtype=np.float64)
    poisson_ratio = np.asarray(poisson_ratio, dtype=np.float64)
    return youngs_modulus / (3.0 * (1.0 - 2.0 * poisson_ratio)), youngs_modulus / (2.0 * (1.0 + poisson_ratio))


def small_strain(deformation) -> np.ndarray:
    """(N, 3, 3) eps = sym(F - I) of F rows: reduced (N, 5) (eps_zz = F_zz - 1, no xz / yz parts) or full (N, 9)."""
    if _layout(deformation).size == FULL:
        gradient = deformation.reshape(-1, 3, 3)
        strain = 0.5 * (gradient + np.swapaxes(gradient, 1, 2))
        for axis in range(3):
            strain[:, axis, axis] -= 1.0
        return strain
    strain = np.zeros((len(deformation), 3, 3))
    strain[:, 0, 0] = deformation[:, 0] - 1.0
    strain[:, 1, 1] = deformation[:, 3] - 1.0
    strain[:, 2, 2] = deformation[:, 4] - 1.0
    strain[:, 0, 1] = strain[:, 1, 0] = 0.5 * (deformation[:, 1] + deformation[:, 2])
    return strain


def _pairs(tensor, layout) -> np.ndarray:
    """(N, 5 | 9) entries of (N, 3, 3) tensors at the layout's pairs."""
    return tensor[:, layout.rows, layout.columns]


def _deviator(tensor) -> np.ndarray:
    trace = np.trace(tensor, axis1=1, axis2=2)
    return tensor - trace[:, None, None] / 3.0 * np.eye(3)


def _norm(tensor) -> np.ndarray:
    return np.sqrt(np.einsum('nij,nij->n', tensor, tensor))


def _elastic_tangent(bulk, shear, count, layout) -> np.ndarray:
    """(N, k, k) C = K 1 (x) 1 + 2 G I_dev at the layout's pairs."""
    return (np.broadcast_to(bulk, count)[:, None, None] * layout.one_one
            + 2.0 * np.broadcast_to(shear, count)[:, None, None] * layout.deviatoric)


class Parameters:
    """Per-point material parameters (arrays (N,) or numbers): youngs_modulus, poisson_ratio and the model's own
    (Law.constants); varying: names of those whose values follow the temperature; stiffness (linear_elastic): an
    anisotropic C in place of E and nu."""

    varying = frozenset()
    stiffness = None

    def __init__(self, **values):
        self.__dict__.update(values)


@dataclass(frozen=True)
class LawStep:
    """One increment as a law sees it at its points: its length [s] (0: no creep, the elastic response), the absolute
    temperature [K] at its start and end ((N,) arrays or numbers; None: unknown, a law that reads it raises), relaxed: a
    stationary increment, whose viscoelastic branches carry no stress, and cache: what a law keeps over the Newton
    iterations of the increment."""
    time_step: float = 0.0
    temperature_start: object = None
    temperature_end: object = None
    relaxed: bool = False
    cache: dict = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class Law:
    """A material model: respond(deformation, parameters, history, step) -> (P (N, k), A (N, k, k), trial history,
    Cauchy (N, 3, 3)); constants: the Parameters it reads besides youngs_modulus / poisson_ratio; history: ((array
    name, shape per point), ...), all 0 at rest; equivalent: the history array of its accumulated equivalent inelastic
    strain ('' = none); finite: total Lagrangian at any strain (else small strain); factors: {constant: name of the
    temperature factor that may multiply it}; check(constants, refuse): ValueError for constants out of range,
    refuse(message, consequence) for those that can still be computed; elastic_constants: E and nu give its stress;
    reads_temperature: needs the temperatures of LawStep whatever its factors (a function of the constants: with some
    of them); convert(values) -> constants for a law whose constants are not all numbers (it fills in and checks them);
    start(constants, count) -> further history arrays, not all 0 at rest."""
    respond: Callable
    constants: tuple = ()
    history: tuple = ()
    equivalent: str = ''
    finite: bool = False
    factors: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))
    check: Callable | None = None
    elastic_constants: bool = True
    reads_temperature: bool | Callable = False
    convert: Callable | None = None
    start: Callable | None = None


def initial_history(model, count, constants=None) -> dict:
    """Committed history of `count` points at rest (Law.history: inelastic strain (N, 3, 3), its accumulated equivalent
    (N,), back stress or back strains (N, 3, 3), Anand's s - s0 [Pa] (N,), inelastic work [J/m^3] (N,); only what the
    model keeps, with Law.start's arrays of its checked constants)."""
    law = LAWS[model]
    history = {name: np.zeros((count,) + shape) for name, shape in law.history}
    if law.start is not None:
        if constants is None:
            raise ValueError(f'the history of {model} depends on its constants')
        history.update(law.start(constants, count))
    return history


def reads_temperature(model, constants) -> bool:
    """The law needs the absolute temperature with these constants (raw values do), its factors aside."""
    reads = LAWS[model].reads_temperature
    return bool(reads(constants)) if callable(reads) else reads


def evaluate(model, deformation, parameters, history, time_step) -> tuple:
    """(P (N, k), A (N, k, k), trial history, Cauchy stress (N, 3, 3)) of `model` at F rows (N, k), k = 5 (reduced
    2D) or 9 (full 3D), from the committed history; time_step [s] (creep: 0 = no creep, the elastic response) or a
    LawStep. Without thermal strain (material_points.MaterialGroup adds it)."""
    law = LAWS.get(model)
    if law is None:
        raise ValueError(f"material model must be one of {', '.join(MODELS)}, got {model!r}")
    step = time_step if isinstance(time_step, LawStep) else LawStep(time_step)
    return law.respond(deformation, parameters, history, step)


def checked_constants(model, values, refuse) -> dict:
    """The constants of `model` picked from values as floats; ValueError for a missing, non-finite or out-of-range one,
    refuse(message, consequence) for softening (hardening < 0) and a negative Mooney-Rivlin constant. A law with
    Law.convert fills in and checks its own."""
    law = LAWS.get(model)
    if law is None:
        raise ValueError(f"material_model must be one of {', '.join(MODELS)}, got {model!r}")
    if law.convert is not None:
        return law.convert(values)
    missing = [name for name in law.constants if values.get(name) is None]
    if missing:
        raise ValueError(f"material_model {model} needs {', '.join(missing)}")
    constants = {name: float(values[name]) for name in law.constants}
    infinite = [name for name in law.constants if not math.isfinite(constants[name])]
    if infinite:
        raise ValueError(f"material_model {model} needs finite {', '.join(infinite)}")
    if law.check is not None:
        law.check(constants, refuse)
    return constants


def _linear_elastic_law(deformation, parameters, history, step) -> tuple:
    layout = _layout(deformation)
    stress = linear_elastic_stress(deformation, parameters)
    if parameters.stiffness is not None:
        return _pairs(stress, layout), parameters.stiffness.tangent(), {}, stress
    bulk, shear = _small_strain_moduli(parameters)
    return _pairs(stress, layout), _elastic_tangent(bulk, shear, len(stress), layout), {}, stress


def _hyperelastic_law(reduced_stress, full_stress, deformation, parameters, history, step) -> tuple:
    if _layout(deformation).size == FULL:
        first, tangent = _complex_step_3d(full_stress, deformation, parameters)
        return first, tangent, {}, _cauchy_3d(deformation, first)
    first, tangent = _complex_step(reduced_stress, deformation, parameters)
    return first, tangent, {}, _cauchy(deformation, first)


def _j2_law(deformation, parameters, history, step) -> tuple:
    layout = _layout(deformation)
    return _j2_return(small_strain(deformation), *_small_strain_moduli(parameters), parameters, history, layout)


def _creep_law(model, deformation, parameters, history, step) -> tuple:
    layout = _layout(deformation)
    return _creep_return(model, small_strain(deformation), *_small_strain_moduli(parameters), parameters, history,
                         step.time_step, layout)


def _anand_law(deformation, parameters, history, step) -> tuple:
    from .inelastic_laws import anand_increments
    layout = _layout(deformation)
    strain = small_strain(deformation)
    if step.time_step > 0.0 and step.temperature_end is None:
        raise ValueError('anand needs the temperature of the points (LawStep.temperature_end)')
    resistance = parameters.anand_s0 + history['resistance_change']
    updated = resistance.copy()

    def increments(q_trial, shear, active):
        temperature = _restricted(step.temperature_end, active, len(strain))
        increment, slope, updated[active] = anand_increments(q_trial, shear, resistance[active], parameters,
                                                             temperature, step.time_step)
        return increment, slope
    first, tangent, trial, stress = _radial_flow(strain, *_small_strain_moduli(parameters), history, step.time_step,
                                                 layout, 'viscoplastic_strain', increments)
    trial['resistance_change'] = updated - parameters.anand_s0
    return first, tangent, trial, stress


def _chaboche_law(deformation, parameters, history, step) -> tuple:
    from .inelastic_laws import chaboche_return
    layout = _layout(deformation)
    strain = small_strain(deformation)
    count = len(strain)
    bulk, shear = (np.broadcast_to(value, count) for value in _small_strain_moduli(parameters))
    volumetric = np.trace(strain, axis1=1, axis2=2)   # the plastic strain is a deviator
    deviator, trial, data = chaboche_return(
        2.0 * shear[:, None, None] * _deviator(strain - history['plastic_strain']), shear, parameters, history)
    stress = (bulk * volumetric)[:, None, None] * np.eye(3) + deviator
    tangent = _elastic_tangent(bulk, shear, count, layout)
    if data is not None:
        rows, theta, normal_factor, coupling, normal, turned = data
        double = 2.0 * shear[rows]
        normal, turned = _pairs(normal, layout), _pairs(turned, layout)
        mixed = turned[:, :, None] * normal[:, None, :]
        tangent[rows] = (bulk[rows][:, None, None] * layout.one_one
                         + (double * theta)[:, None, None] * layout.deviatoric
                         + (double * normal_factor)[:, None, None] * normal[:, :, None] * normal[:, None, :]
                         - (0.5 * double * coupling)[:, None, None] * (mixed + np.swapaxes(mixed, 1, 2)))
    return _pairs(stress, layout), tangent, trial, stress


def _viscoelastic_law(deformation, parameters, history, step) -> tuple:
    layout = _layout(deformation)
    stress, increment, trial = viscoelastic_laws.viscoelastic_response(
        small_strain(deformation), *_small_strain_moduli(parameters), parameters, history, step)
    if increment.tangent is None:   # the same for every iteration of the increment
        increment.tangent = _elastic_tangent(increment.bulk, increment.shear, len(stress), layout)
        increment.tangent.flags.writeable = False
    return _pairs(stress, layout), increment.tangent, trial, stress


def _check_mooney(constants, refuse) -> None:
    if not (constants['c10'] + constants['c01'] > 0.0 and constants['bulk_modulus'] > 0.0):
        raise ValueError('mooney_rivlin needs c10 + c01 > 0 and bulk_modulus > 0')
    if min(constants['c10'], constants['c01']) < 0.0:
        refuse('mooney_rivlin needs c10, c01 >= 0', MOONEY_CONSEQUENCE)


def _check_j2(constants, refuse) -> None:
    if not constants['yield_stress'] > 0.0:
        raise ValueError('j2_plasticity needs yield_stress > 0')
    if min(constants['isotropic_hardening'], constants['kinematic_hardening']) < 0.0:
        refuse('j2_plasticity needs hardening moduli >= 0', SOFTENING_CONSEQUENCE)


def _check_creep(constants, refuse) -> None:
    if not (constants['creep_coefficient'] >= 0.0 and constants['creep_exponent'] >= 1.0):
        raise ValueError('creep needs creep_coefficient >= 0 and creep_exponent >= 1 (below 1 the rate has an '
                         'infinite slope at zero stress and the backward-Euler return does not converge)')
    if 'creep_reference_stress' in constants and not constants['creep_reference_stress'] > 0.0:
        raise ValueError('garofalo_creep needs creep_reference_stress > 0')


def _check_anand(constants, refuse) -> None:
    positive = ('anand_s0', 'anand_rate', 'anand_xi', 'anand_m', 'anand_s_hat')
    if not (all(constants[name] > 0.0 for name in positive) and constants['anand_a'] >= 1.0
            and min(constants['anand_q_over_r'], constants['anand_h0'], constants['anand_n']) >= 0.0):
        raise ValueError(f"anand needs {', '.join(positive)} > 0, anand_q_over_r, anand_h0, anand_n >= 0 and anand_a "
                         '>= 1 (below 1 the resistance reaches its saturation with an infinite slope, where the '
                         'implicit update has no tangent)')


def _check_chaboche(constants, refuse) -> None:
    if not (constants['yield_stress'] > 0.0 and constants['yield_stress'] + constants['voce_stress'] > 0.0):
        raise ValueError('chaboche_plasticity needs yield_stress > 0 and yield_stress + voce_stress > 0')
    names = [name for name in _CHABOCHE if name == 'voce_rate' or name.startswith('kinematic_')]
    if min(constants[name] for name in names) < 0.0:
        raise ValueError(f"chaboche_plasticity needs {', '.join(names)} >= 0")
    if constants['isotropic_hardening'] < 0.0:
        refuse('chaboche_plasticity needs isotropic_hardening >= 0', SOFTENING_CONSEQUENCE)


def linear_elastic_stress(deformation, parameters) -> np.ndarray:
    """(N, 3, 3) sigma = K tr(eps) I + 2 G dev(eps), or C : eps of Parameters.stiffness, of linear_elastic at F rows
    (N, 5 | 9), without its tangent."""
    if parameters.stiffness is not None:
        return parameters.stiffness.stress(deformation, _layout(deformation))
    strain = small_strain(deformation)
    bulk, shear = _small_strain_moduli(parameters)
    return (np.broadcast_to(bulk, len(strain))[:, None, None] * np.trace(strain, axis1=1, axis2=2)[:, None, None]
            * np.eye(3) + 2.0 * np.broadcast_to(shear, len(strain))[:, None, None] * _deviator(strain))


def _small_strain_moduli(parameters) -> tuple:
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


# ---- hyperelastic models, full 3D F (9 columns F_iJ at 3 i + J; written-out cofactors, complex-safe) ----
def _cofactor_3d(f) -> tuple:
    """(cof F as 9 columns at 3 i + J (dJ / dF_iJ; F^-T = cof / J), J = det F) of full F rows (N, 9)."""
    f00, f01, f02, f10, f11, f12, f20, f21, f22 = (f[:, index] for index in range(9))
    cofactor = [f11 * f22 - f12 * f21, f12 * f20 - f10 * f22, f10 * f21 - f11 * f20,
                f02 * f21 - f01 * f22, f00 * f22 - f02 * f20, f01 * f20 - f00 * f21,
                f01 * f12 - f02 * f11, f02 * f10 - f00 * f12, f00 * f11 - f01 * f10]
    return cofactor, f00 * cofactor[0] + f01 * cofactor[1] + f02 * cofactor[2]


def _neo_hookean_3d(deformation, parameters):
    """P = mu (F - F^-T) + lambda ln J F^-T (N, 9) of the compressible neo-Hookean solid (mu = G, lambda = K -
    2 G / 3)."""
    bulk, shear = lame(parameters.youngs_modulus, parameters.poisson_ratio)
    lam = bulk - 2.0 * shear / 3.0
    cofactor, volume = _cofactor_3d(deformation)
    if np.any(np.real(volume) <= 0.0):
        raise FloatingPointError('neo_hookean: J <= 0 (an element inverted); use more load steps or a finer mesh')
    inverse_t = np.stack(cofactor, axis=1) / volume[:, None]
    return (np.asarray(shear)[..., None] * (deformation - inverse_t)
            + (np.asarray(lam)[..., None] * np.log(volume)[:, None]) * inverse_t)


def _mooney_rivlin_3d(deformation, parameters):
    """P = F S (N, 9) of the decoupled Mooney-Rivlin solid: S = 2 c10 J^-2/3 (I - I1 / 3 C^-1) + 2 c01 J^-4/3 (I1 I - C
    - 2 / 3 I2 C^-1) + kappa (J - 1) J C^-1 (I1, I2 of C = F^T F)."""
    c10, c01, kappa = (np.asarray(value) for value in (parameters.c10, parameters.c01, parameters.bulk_modulus))
    f = deformation
    _, volume = _cofactor_3d(f)
    if np.any(np.real(volume) <= 0.0):
        raise FloatingPointError('mooney_rivlin: J <= 0 (an element inverted); use more load steps or a finer mesh')

    def right(row, column):   # C_IJ = sum_k F_kI F_kJ
        return sum(f[:, 3 * k + row] * f[:, 3 * k + column] for k in range(3))
    c00, c11, c22, c01_, c02, c12 = right(0, 0), right(1, 1), right(2, 2), right(0, 1), right(0, 2), right(1, 2)
    first_invariant = c00 + c11 + c22
    square_trace = c00 * c00 + c11 * c11 + c22 * c22 + 2.0 * (c01_ * c01_ + c02 * c02 + c12 * c12)
    second_invariant = 0.5 * (first_invariant * first_invariant - square_trace)
    determinant = volume * volume   # det C = J^2
    inverse = {(0, 0): (c11 * c22 - c12 * c12) / determinant, (1, 1): (c00 * c22 - c02 * c02) / determinant,
               (2, 2): (c00 * c11 - c01_ * c01_) / determinant, (0, 1): (c02 * c12 - c01_ * c22) / determinant,
               (0, 2): (c01_ * c12 - c02 * c11) / determinant, (1, 2): (c01_ * c02 - c00 * c12) / determinant}
    right_values = {(0, 0): c00, (1, 1): c11, (2, 2): c22, (0, 1): c01_, (0, 2): c02, (1, 2): c12}
    first_scale = 2.0 * c10 * volume ** (-2.0 / 3.0)
    second_scale = 2.0 * c01 * volume ** (-4.0 / 3.0)
    volume_scale = kappa * (volume - 1.0) * volume
    second = {}
    for key, inverse_value in inverse.items():
        identity_part = 1.0 if key[0] == key[1] else 0.0
        second[key] = (first_scale * (identity_part - first_invariant / 3.0 * inverse_value)
                       + second_scale * (first_invariant * identity_part - right_values[key]
                                         - 2.0 / 3.0 * second_invariant * inverse_value)
                       + volume_scale * inverse_value)

    def s(row, column):
        return second[(row, column) if row <= column else (column, row)]
    return np.stack([sum(f[:, 3 * i + k] * s(k, j) for k in range(3)) for i in range(3) for j in range(3)], axis=1)


def _sliced(parameters, rows, count):
    """Parameters with every per-point array (count,) cut to rows (numbers kept)."""
    return Parameters(**{name: (value[rows] if np.ndim(value) and np.shape(value)[0] == count else value)
                         for name, value in vars(parameters).items()})


def _complex_step_3d(stress_function, deformation, parameters) -> tuple:
    """(P (N, 9), A (N, 9, 9)) with A[:, a, b] = Im P(F + i h e_b)_a / h, over point slices of COMPLEX_STEP_POINTS."""
    count = len(deformation)
    first = np.empty((count, FULL))
    tangent = np.empty((count, FULL, FULL))
    for start in range(0, count, COMPLEX_STEP_POINTS):
        rows = slice(start, min(start + COMPLEX_STEP_POINTS, count))
        local = _sliced(parameters, rows, count)
        values = deformation[rows]
        first[rows] = np.real(stress_function(values, local))
        perturbed = values.astype(np.complex128)
        for column in range(FULL):
            perturbed[:, column] += 1j * COMPLEX_STEP
            tangent[rows, :, column] = np.imag(stress_function(perturbed, local)) / COMPLEX_STEP
            perturbed[:, column] = values[:, column]
    return first, tangent


def _cauchy_3d(deformation, first) -> np.ndarray:
    """(N, 3, 3) sigma = P F^T / J of full P and F rows (written out)."""
    _, volume = _cofactor_3d(deformation)
    stress = np.empty((len(deformation), 3, 3))
    for i in range(3):
        for j in range(i, 3):
            value = sum(first[:, 3 * i + k] * deformation[:, 3 * j + k] for k in range(3)) / volume
            stress[:, i, j] = value
            stress[:, j, i] = value
    return stress


def green_lagrange_3d(deformation) -> np.ndarray:
    """(N, 3, 3) E = (F^T F - I) / 2 of full F rows (written out)."""
    strain = np.empty((len(deformation), 3, 3))
    for row in range(3):
        for column in range(row, 3):
            value = 0.5 * (sum(deformation[:, 3 * k + row] * deformation[:, 3 * k + column] for k in range(3))
                           - (1.0 if row == column else 0.0))
            strain[:, row, column] = value
            strain[:, column, row] = value
    return strain


# ---- J2 plasticity (small strain) ----
def _j2_return(strain, bulk, shear, parameters, history, layout) -> tuple:
    count = len(strain)
    bulk = np.broadcast_to(np.asarray(bulk, dtype=np.float64), count)
    shear = np.broadcast_to(np.asarray(shear, dtype=np.float64), count)
    yield_stress = np.broadcast_to(np.asarray(parameters.yield_stress, dtype=np.float64), count)
    isotropic = np.broadcast_to(np.asarray(parameters.isotropic_hardening, dtype=np.float64), count)
    kinematic = np.broadcast_to(np.asarray(parameters.kinematic_hardening, dtype=np.float64), count)
    plastic = history['plastic_strain']
    alpha = history['equivalent_plastic_strain']
    if 'kinematic_hardening' in parameters.varying:
        back = (2.0 / 3.0 * kinematic)[:, None, None] * plastic
    else:
        back = history['back_stress']
    elastic = strain - plastic
    volumetric = np.trace(elastic, axis1=1, axis2=2)
    trial_deviator = 2.0 * shear[:, None, None] * _deviator(elastic)
    relative = trial_deviator - back
    relative_norm = _norm(relative)
    radius = math.sqrt(2.0 / 3.0) * (yield_stress + isotropic * alpha)
    overstress = relative_norm - radius
    yielding = overstress > 1e-12 * yield_stress
    hardening = isotropic + kinematic   # > -3 G (NonlinearSolidPhysics._check_softening): the return is unique
    increment = np.where(yielding, overstress / (2.0 * shear + 2.0 / 3.0 * hardening), 0.0)
    if np.any(isotropic < 0.0) and np.any(
            yield_stress + isotropic * (alpha + math.sqrt(2.0 / 3.0) * increment) <= 0.0):
        raise FloatingPointError('j2_plasticity: the softening has used up the yield stress (isotropic_hardening x '
                                 'equivalent plastic strain <= -yield_stress)')
    safe_norm = np.where(relative_norm > 0.0, relative_norm, 1.0)
    direction = relative / safe_norm[:, None, None]
    deviator = trial_deviator - (2.0 * shear * increment)[:, None, None] * direction
    stress = bulk[:, None, None] * volumetric[:, None, None] * np.eye(3) + deviator
    equivalent = math.sqrt(2.0 / 3.0) * increment
    # int beta : d eps_p over the step with beta linear along `direction` (header)
    back_work = increment * (np.einsum('nij,nij->n', back, direction) + kinematic * increment / 3.0)
    trial = {'plastic_strain': plastic + increment[:, None, None] * direction,
             'equivalent_plastic_strain': alpha + equivalent,
             'back_stress': back + (2.0 / 3.0 * kinematic * increment)[:, None, None] * direction,
             'inelastic_work': (history['inelastic_work'] + (yield_stress + isotropic * (alpha + 0.5 * equivalent))
                                * equivalent + back_work)}
    theta = np.where(yielding, 1.0 - 2.0 * shear * increment / safe_norm, 1.0)
    theta_bar = np.where(yielding, 1.0 / (1.0 + hardening / (3.0 * shear)) - (1.0 - theta), 0.0)
    direction_pairs = _pairs(direction, layout)
    tangent = (bulk[:, None, None] * layout.one_one + (2.0 * shear * theta)[:, None, None] * layout.deviatoric
               - (2.0 * shear * theta_bar)[:, None, None] * direction_pairs[:, :, None] * direction_pairs[:, None, :])
    return _pairs(stress, layout), tangent, trial, stress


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


def _creep_return(model, strain, bulk, shear, parameters, history, time_step, layout) -> tuple:
    count = len(strain)

    def increments(q_trial, g, active):
        params = Parameters(**{name: _restricted(getattr(parameters, name, None), active, count)
                               for name in ('creep_coefficient', 'creep_exponent', 'creep_reference_stress')})
        step = np.zeros(q_trial.size)
        limit = q_trial / (3.0 * g)
        converged = False
        with np.errstate(over='ignore', invalid='ignore'):
            for _ in range(CREEP_MAX_ITERATIONS):
                rate, slope = creep_rate(model, q_trial - 3.0 * g * step, params)
                residual = step - time_step * rate
                derivative = 1.0 + 3.0 * g * time_step * slope
                change = -residual / derivative
                if not np.all(np.isfinite(change)):   # the rate at the trial stress overflows
                    break
                step = np.minimum(step + change, limit)
                if np.all(np.abs(change) <= CREEP_TOLERANCE * np.maximum(step, 1e-300) + 1e-300):
                    converged = True
                    break
        if converged:
            _, slope = creep_rate(model, q_trial - 3.0 * g * step, params)
            return step, time_step * slope / (1.0 + 3.0 * g * time_step * slope)
        from .inelastic_laws import creep_increments
        step, slope = creep_increments(model, q_trial, g, params, time_step)
        return step, slope / (1.0 + 3.0 * g * slope)
    return _radial_flow(strain, bulk, shear, history, time_step, layout, 'creep_strain', increments)


def _radial_flow(strain, bulk, shear, history, time_step, layout, strain_name, increments) -> tuple:
    """(P pairs, A, trial history, Cauchy) of a deviatoric flow along the trial deviator (header): increments(q_trial,
    G, active) -> (d, dd / dq_trial) at the points `active` (bool mask) with a trial stress, in a step of time_step > 0;
    strain_name, equivalent_<strain_name> and inelastic_work are the history arrays."""
    count = len(strain)
    bulk = np.broadcast_to(np.asarray(bulk, dtype=np.float64), count)
    shear = np.broadcast_to(np.asarray(shear, dtype=np.float64), count)
    flowed = history[strain_name]
    elastic = strain - flowed
    volumetric = np.trace(elastic, axis1=1, axis2=2)
    trial_deviator = 2.0 * shear[:, None, None] * _deviator(elastic)
    trial_norm = _norm(trial_deviator)
    trial_stress = math.sqrt(1.5) * trial_norm
    increment = np.zeros(count)
    slope_term = np.zeros(count)
    active = (trial_stress > 0.0) & (time_step > 0.0)
    if np.any(active):
        increment[active], slope_term[active] = increments(trial_stress[active], shear[active], active)
    safe_norm = np.where(trial_norm > 0.0, trial_norm, 1.0)
    direction = trial_deviator / safe_norm[:, None, None]
    safe_stress = np.where(trial_stress > 0.0, trial_stress, 1.0)
    theta = np.where(active, 1.0 - 3.0 * shear * increment / safe_stress, 1.0)
    deviator = theta[:, None, None] * trial_deviator
    stress = bulk[:, None, None] * volumetric[:, None, None] * np.eye(3) + deviator
    flow = 1.5 * trial_deviator / safe_stress[:, None, None]   # 3/2 s / q
    trial = {strain_name: flowed + increment[:, None, None] * flow,
             f'equivalent_{strain_name}': history[f'equivalent_{strain_name}'] + increment,
             'inelastic_work': history['inelastic_work'] + (trial_stress - 3.0 * shear * increment) * increment}
    extra = np.where(active, 3.0 * shear * (increment / safe_stress - slope_term), 0.0)
    direction_pairs = _pairs(direction, layout)
    tangent = (bulk[:, None, None] * layout.one_one + (2.0 * shear * theta)[:, None, None] * layout.deviatoric
               + (2.0 * shear * extra)[:, None, None] * direction_pairs[:, :, None] * direction_pairs[:, None, :])
    return _pairs(stress, layout), tangent, trial, stress


def _restricted(value, mask, count):
    """value at the masked points (an array of `count` values) or the number itself (None stays None)."""
    if value is None or np.ndim(value) == 0:
        return value
    return np.broadcast_to(np.asarray(value, dtype=np.float64), count)[mask]


def von_mises(stress) -> np.ndarray:
    """(N,) sqrt(3/2) |dev sigma| of (N, 3, 3) stresses."""
    return math.sqrt(1.5) * _norm(_deviator(stress))


# ---- the laws by name (setting material_model) ----
_CREEP_HISTORY = (('creep_strain', (3, 3)), ('equivalent_creep_strain', ()), ('inelastic_work', ()))
_CREEP_FACTORS = MappingProxyType({'creep_coefficient': 'creep_rate_factor', **ELASTIC_FACTORS})
_ANAND = ('anand_s0', 'anand_q_over_r', 'anand_rate', 'anand_xi', 'anand_m', 'anand_h0', 'anand_s_hat', 'anand_n',
          'anand_a')
_CHABOCHE = ('yield_stress', 'isotropic_hardening', 'voce_stress', 'voce_rate',
             *(f'kinematic_{kind}_{index}' for index in (1, 2, 3) for kind in ('modulus', 'recovery')))
LAWS = MappingProxyType({
    'linear_elastic': Law(_linear_elastic_law, factors=ELASTIC_FACTORS),
    'neo_hookean': Law(partial(_hyperelastic_law, _neo_hookean, _neo_hookean_3d), finite=True,
                       factors=ELASTIC_FACTORS),
    'mooney_rivlin': Law(partial(_hyperelastic_law, _mooney_rivlin, _mooney_rivlin_3d),
                         constants=('c10', 'c01', 'bulk_modulus'), finite=True, check=_check_mooney,
                         elastic_constants=False),
    'j2_plasticity': Law(
        _j2_law, constants=('yield_stress', 'isotropic_hardening', 'kinematic_hardening'),
        history=(('plastic_strain', (3, 3)), ('equivalent_plastic_strain', ()), ('back_stress', (3, 3)),
                 ('inelastic_work', ())),
        equivalent='equivalent_plastic_strain', check=_check_j2,
        factors=MappingProxyType({'yield_stress': 'yield_stress_factor', 'isotropic_hardening': 'hardening_factor',
                                  'kinematic_hardening': 'hardening_factor', **ELASTIC_FACTORS})),
    'norton_creep': Law(partial(_creep_law, 'norton_creep'), constants=('creep_coefficient', 'creep_exponent'),
                        history=_CREEP_HISTORY, equivalent='equivalent_creep_strain', factors=_CREEP_FACTORS,
                        check=_check_creep),
    'garofalo_creep': Law(
        partial(_creep_law, 'garofalo_creep'),
        constants=('creep_coefficient', 'creep_exponent', 'creep_reference_stress'), history=_CREEP_HISTORY,
        equivalent='equivalent_creep_strain', factors=_CREEP_FACTORS, check=_check_creep),
    'anand': Law(
        _anand_law, constants=_ANAND,
        history=(('viscoplastic_strain', (3, 3)), ('equivalent_viscoplastic_strain', ()), ('resistance_change', ()),
                 ('inelastic_work', ())),
        equivalent='equivalent_viscoplastic_strain', check=_check_anand, factors=ELASTIC_FACTORS,
        reads_temperature=True),
    'chaboche_plasticity': Law(
        _chaboche_law, constants=_CHABOCHE,
        history=(('plastic_strain', (3, 3)), ('equivalent_plastic_strain', ()),
                 *((f'back_strain_{index}', (3, 3)) for index in (1, 2, 3)), ('inelastic_work', ())),
        equivalent='equivalent_plastic_strain', check=_check_chaboche,
        factors=MappingProxyType({'yield_stress': 'yield_stress_factor',
                                  **dict.fromkeys(('isotropic_hardening', 'voce_stress', 'kinematic_modulus_1',
                                                   'kinematic_modulus_2', 'kinematic_modulus_3'),
                                                  'hardening_factor'), **ELASTIC_FACTORS})),
    'viscoelastic': Law(
        _viscoelastic_law, constants=tuple(viscoelastic_laws.DEFAULTS),
        history=(('mechanical_strain', (6,)), ('inelastic_work', ())),
        reads_temperature=viscoelastic_laws.follows_temperature, convert=viscoelastic_laws.checked_viscoelastic,
        start=viscoelastic_laws.start_history),
})
MODELS = tuple(LAWS)
HYPERELASTIC = tuple(name for name, law in LAWS.items() if law.finite)
CREEP = ('norton_creep', 'garofalo_creep')
RATE_DEPENDENT = CREEP + ('anand',)   # flow only while time passes
INELASTIC = tuple(name for name, law in LAWS.items() if law.equivalent)
SMALL_STRAIN = tuple(name for name, law in LAWS.items() if not law.finite)
