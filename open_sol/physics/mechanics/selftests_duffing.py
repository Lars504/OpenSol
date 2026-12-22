"""Self-tests of the reduced-order Duffing models of the solid modes (duffing.py, features duffing_coefficients /
duffing_response): the pure functions against closed forms and a time integration (CPU, no model), a clamped-clamped
beam on triangles and on tetrahedra against the single-mode Galerkin cubic coefficient (model runs, eigenfrequency
study), and the validation refusals. definition / definition3d register them."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...core.model_check import ModelCheck
from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

UM = 1e-6
_SOLID = 'solid'
_SOLID_TYPE = 'solid_mechanics'   # = selftests.SOLID_TYPE_NAME


# ---- duffing_unit (CPU, no model): pinned_duffing_fit and modal_force_fit recover the coefficients of exact
# polynomial samples (q^4, q^5 nuisance terms included); sample_mode + fit_mode on a 1-DOF Newton "solver" (warm-started
# from its last state, restart to 0) recover beta / alpha and k_lin = k; backbone_coefficient against the period of an
# RK4 free oscillation (omega / omega0 - 1 over the half peak-to-peak amplitude squared: hardening and softening with
# beta, a = 0.02, the next-order terms ~ 1e-3 of kappa); scaled_response_roots solve their cubic, show three roots
# nowhere at 0.97 g_c and somewhere at 1.03 g_c (g_c = 8 / (3 sqrt 3)), and driven_response turns bistable between 0.97
# and 1.03 x critical_drive_force with its peak F Q / k at f0 (1 + kappa a_p^2), also at a shift of 2; a softening drive
# whose peak would lie below 0 Hz ends on the backbone at 0 Hz (a^2 |kappa| = 1) with no peak frequency; a
# DuffingResponse read twice there warns once; kappa = 0 gives the exact linear
# response within 3 / Q (the near-resonance approximation, Q = 1e4).
_FIT_TOLERANCE = 1e-8               # exact polynomial samples, 4 scaled columns
_SAMPLE_TOLERANCE = 1e-7            # samples converged to 1e-14 relative
_K_LIN_TOLERANCE = 1e-5             # the +-1e-3 f_max pair: nonlinear share ~ 0.1 x 1e-6 left in k_lin
_KAPPA_TOLERANCE = 1e-2             # RK4 period vs the second-order backbone
_ROOT_TOLERANCE = 1e-10             # residual of the polished roots / g
_LINEAR_RESPONSE_TOLERANCE = 1e-3   # near-resonance first-order model vs the exact linear response (~3 / Q)
_PEAK_TOLERANCE = 1e-9
_EXTRAPOLATED_TOLERANCE = 1e-6      # peak past the one-mode range (nearly double cubic root, ~1e-9)
_ZERO_FREQUENCY_TOLERANCE = 1e-2    # amplitude at the first frequency above 0 Hz (grid step f0 / 400: ~1e-3)
_CRITICAL_MARGIN = 0.03             # g / g_c (drive^2) = 1 -+ this around the onset of bistability


def _period(mass, stiffness, quadratic, cubic, amplitude):
    """(period, (q_max - q_min) / 2) of the free oscillation of m q'' + k q + beta q^2 + alpha q^3 = 0 from q =
    amplitude, q' = 0 (RK4, 4000 steps per linear period; the return to the maximum by the q' sign change, linear in t
    to third order there)."""
    omega0 = math.sqrt(stiffness / mass)
    period0 = 2.0 * math.pi / omega0
    dt = period0 / 4000.0

    def acceleration(q):
        return -(stiffness * q + quadratic * q * q + cubic * q ** 3) / mass

    q, v, t, lowest = float(amplitude), 0.0, 0.0, float(amplitude)
    while t < 3.0 * period0:
        k1q, k1v = v, acceleration(q)
        k2q, k2v = v + 0.5 * dt * k1v, acceleration(q + 0.5 * dt * k1q)
        k3q, k3v = v + 0.5 * dt * k2v, acceleration(q + 0.5 * dt * k2q)
        k4q, k4v = v + dt * k3v, acceleration(q + dt * k3q)
        q_next = q + dt / 6.0 * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        v_next = v + dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        lowest = min(lowest, q_next)
        if t > 0.5 * period0 and v > 0.0 >= v_next:
            return t + dt * v / (v - v_next), 0.5 * (amplitude - lowest)
        q, v, t = q_next, v_next, t + dt
    raise RuntimeError('duffing_unit: the free oscillation did not return to its maximum within 3 periods')


def _one_dof_solver(stiffness, quadratic, cubic):
    """(solve(f) -> (q, ''), restart()) of k q + beta q^2 + alpha q^3 = f by Newton from the last solution."""
    last = [0.0]

    def solve(force):
        q = last[0]
        for _ in range(100):
            residual = stiffness * q + quadratic * q * q + cubic * q ** 3 - force
            step = residual / (stiffness + 2.0 * quadratic * q + 3.0 * cubic * q * q)
            q -= step
            if abs(step) <= 1e-15 * max(abs(q), 1e-300):
                break
        last[0] = q
        return q, ''

    def restart():
        last[0] = 0.0

    return solve, restart


def _fit_errors(errors, tolerances, details):
    from .duffing import fit_mode, modal_force_fit, pinned_duffing_fit, sample_mode
    stiffness, beta, alpha, c3, c4 = 2.0e3, 2.0e10, 2.0e18, 2.0e25, -1.0e33   # shares at 1e-8 m: 0.1, 0.1, 0.1, 5e-3
    q = 1e-8 * np.concatenate([np.arange(1, 7) / 6.0, -np.arange(1, 7) / 6.0])
    forces = stiffness * q + beta * q ** 2 + alpha * q ** 3 + c3 * q ** 4 + c4 * q ** 5
    fitted_beta, fitted_alpha, residual = modal_force_fit(q, forces, stiffness)
    errors['modal_force_fit beta'] = abs(fitted_beta / beta - 1.0)
    errors['modal_force_fit alpha'] = abs(fitted_alpha / alpha - 1.0)
    errors['modal_force_fit residual'] = residual
    symmetric = stiffness * q + alpha * q ** 3 + c4 * q ** 5
    linear = (1e-14, stiffness * 1e-14 + alpha * 1e-42)     # nonlinear share 1e-13: the pinned k's bias enters alpha
                                                            # as share x k / (alpha a^2) (1e-12 gave 4e-8)
    pinned_k, pinned_alpha = pinned_duffing_fit(linear, list(zip(q[:6], symmetric[:6])))
    errors['pinned_duffing_fit k'] = abs(pinned_k / stiffness - 1.0)
    errors['pinned_duffing_fit alpha'] = abs(pinned_alpha / alpha - 1.0)
    for name in ('modal_force_fit beta', 'modal_force_fit alpha', 'modal_force_fit residual', 'pinned_duffing_fit k',
                 'pinned_duffing_fit alpha'):
        tolerances[name] = _FIT_TOLERANCE
    solve, restart = _one_dof_solver(stiffness, beta, alpha)
    samples = sample_mode(solve, restart, stiffness, 1e-9, 0.1, 6, 'duffing_unit')
    fit = fit_mode(1, 1e6, stiffness / (2.0 * math.pi * 1e6) ** 2, stiffness, samples, depth=2.0)
    errors['sample_mode beta'] = abs(fit.quadratic / (2.0 * beta) - 1.0)
    errors['sample_mode alpha'] = abs(fit.cubic / (2.0 * alpha) - 1.0)
    errors['sample_mode k_lin'] = abs(fit.linear_stiffness_error)
    largest = max(abs(value) for value in fit.amplitudes)
    share = (beta * largest + alpha * largest ** 2) / stiffness
    errors['sample_mode share in band'] = 0.0 if 0.7 * 0.1 <= share <= 1.4 * 0.1 else math.inf
    for name in ('sample_mode beta', 'sample_mode alpha'):
        tolerances[name] = _SAMPLE_TOLERANCE
    tolerances['sample_mode k_lin'] = _K_LIN_TOLERANCE
    tolerances['sample_mode share in band'] = 1.0
    details['sample_mode'] = {'quadratic': fit.quadratic, 'cubic': fit.cubic, 'amplitudes': fit.amplitudes,
                              'linear_stiffness_error': fit.linear_stiffness_error, 'share': share}


def _backbone_errors(errors, tolerances, details):
    from .duffing import backbone_coefficient
    for run, (quadratic, cubic) in (('hardening', (0.3, 0.5)), ('softening', (1.0, 0.2))):
        period, amplitude = _period(1.0, 1.0, quadratic, cubic, 0.02)
        measured = (2.0 * math.pi / period - 1.0) / amplitude ** 2
        expected = backbone_coefficient(1.0, quadratic, cubic)
        errors[f'kappa {run}'], tolerances[f'kappa {run}'] = abs(measured / expected - 1.0), _KAPPA_TOLERANCE
        details[f'kappa {run}'] = {'measured': measured, 'expected': expected, 'amplitude': amplitude}


def _response_errors(errors, tolerances, details):
    from .duffing import (ModalFit, critical_amplitude, critical_drive_force, driven_response,
                          scaled_response_roots)
    rng = np.random.default_rng(7)
    detuning = rng.uniform(-5.0, 8.0, 200)
    worst = 0.0
    for drive, sign in ((0.5, 1.0), (4.0, 1.0), (4.0, -1.0), (20.0, -1.0)):
        roots = scaled_response_roots(detuning, drive, sign)
        residual = roots * ((detuning[:, None] - sign * roots) ** 2 + 1.0) - drive
        worst = max(worst, float(np.nanmax(np.abs(residual))) / drive)
    errors['cubic roots'], tolerances['cubic roots'] = worst, _ROOT_TOLERANCE
    critical = 8.0 / (3.0 * math.sqrt(3.0))
    grid = np.linspace(-2.0, 6.0, 80001)
    counts = {}
    for factor in (1.0 - _CRITICAL_MARGIN, 1.0 + _CRITICAL_MARGIN):
        counts[factor] = int(np.count_nonzero(np.isfinite(scaled_response_roots(grid, critical * factor, 1.0)[:, 1])))
    onset = counts[1.0 - _CRITICAL_MARGIN] == 0 and counts[1.0 + _CRITICAL_MARGIN] > 0
    errors['three roots from g_c'], tolerances['three roots from g_c'] = (0.0 if onset else math.inf), 1.0
    frequency, mass, quality = 1e6, 1e-15, 1e4
    stiffness = mass * (2.0 * math.pi * frequency) ** 2
    hardening = ModalFit(1, frequency, mass, stiffness, 0.0, 3e2 * stiffness * 1e12, 0.0, 0.0, (1e-8,), (1.0,))
    kappa = hardening.backbone
    force_c = critical_drive_force(stiffness, kappa, quality)
    bistable = {}
    for factor in (1.0 - _CRITICAL_MARGIN, 1.0 + _CRITICAL_MARGIN):
        bistable[factor] = driven_response(hardening, quality, force_c * math.sqrt(factor), 20001)['bistable']
    onset = not bistable[1.0 - _CRITICAL_MARGIN] and bistable[1.0 + _CRITICAL_MARGIN]
    errors['bistable from F_c'], tolerances['bistable from F_c'] = (0.0 if onset else math.inf), 1.0
    response = driven_response(hardening, quality, 3.0 * force_c, 401)
    peak = 3.0 * force_c * quality / stiffness
    errors['peak F Q / k'] = abs(float(np.nanmax(response['upper'])) / peak - 1.0)
    at_peak = int(np.nanargmax(response['upper']))
    errors['peak frequency'] = abs(response['frequency'][at_peak] / (frequency * (1.0 + kappa * peak ** 2)) - 1.0)
    errors['critical amplitude'] = abs(critical_amplitude(kappa, quality) * math.sqrt(3.0 * math.sqrt(3.0) * quality
                                                                                     * kappa) / 2.0 - 1.0)
    for name in ('peak F Q / k', 'peak frequency', 'critical amplitude'):
        tolerances[name] = _PEAK_TOLERANCE
    linear = ModalFit(1, frequency, mass, stiffness, 0.0, 0.0, 0.0, 0.0, (1e-8,), (1.0,))
    force = 1e-9
    curve = driven_response(linear, quality, force, 401)
    omega = 2.0 * math.pi * curve['frequency']
    omega0 = 2.0 * math.pi * frequency
    exact = force / np.sqrt((stiffness - mass * omega ** 2) ** 2 + (mass * omega0 * omega / quality) ** 2)
    errors['linear limit'] = float(np.max(np.abs(curve['upper'] / exact - 1.0)))
    tolerances['linear limit'] = _LINEAR_RESPONSE_TOLERANCE
    single = np.all(curve['lower'] == curve['upper']) and not np.any(np.isfinite(curve['unstable']))
    errors['linear single-valued'], tolerances['linear single-valued'] = (0.0 if single else math.inf), 1.0
    _extrapolated_errors(errors, tolerances, hardening, quality)
    details['response'] = {'kappa': kappa, 'critical_drive_force': force_c, 'three_root_counts': counts,
                           'bistable': bistable, 'peak': peak}


def _extrapolated_errors(errors, tolerances, hardening, quality):
    """Drives past MAX_BACKBONE_SHIFT: the peak at a shift of 2, a softening drive past 0 Hz, one warning per build."""
    from .duffing import DuffingCoefficients, DuffingResponse, driven_response
    kappa, stiffness, frequency = hardening.backbone, hardening.stiffness, hardening.frequency
    peak = math.sqrt(2.0 / kappa)
    response = driven_response(hardening, quality, peak * stiffness / quality, 401)
    at_peak = int(np.nanargmax(response['upper']))
    errors['extrapolated peak'] = max(abs(response['upper'][at_peak] / peak - 1.0),
                                      abs(response['frequency'][at_peak] / (3.0 * frequency) - 1.0))
    tolerances['extrapolated peak'] = _EXTRAPOLATED_TOLERANCE
    softening = replace(hardening, cubic=-hardening.cubic)
    messages = []
    coefficients = DuffingCoefficients('duffing', [1], 0.1, 6, quality)
    solver = SimpleNamespace(name=_SOLID, eigen_solve=object(), duffing_features=[coefficients],
                             domain=SimpleNamespace(model_check=ModelCheck(report=messages.append)))
    coefficients.store(solver.eigen_solve, (softening,), False)
    reader = DuffingResponse('response', '', 1, math.sqrt(1.5 / kappa) * stiffness / quality, 401)
    reader.result(solver)
    result = reader.result(solver)
    errors['softening to 0 Hz'] = abs(result['series']['response_upper'][0] * math.sqrt(kappa) - 1.0)
    tolerances['softening to 0 Hz'] = _ZERO_FREQUENCY_TOLERANCE
    single = len(messages) == 1 and result['peak_frequency'] is None and bool(np.all(result['x'] > 0.0))
    errors['one warning'], tolerances['one warning'] = (0.0 if single else math.inf), 1.0


def _check_unit(_):
    errors, tolerances, details = {}, {}, {}
    _fit_errors(errors, tolerances, details)
    _backbone_errors(errors, tolerances, details)
    _response_errors(errors, tolerances, details)
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_fem_duffing_beam / solid_fem3d_duffing_beam (model runs, eigenfrequency study, geometric nonlinearity,
# P2, CPU): a stress-free clamped-clamped beam (Fixed on both end faces: a whole-face hold is exactly a clamp, so none of
# the end-face trap of the pinned strings), L = 4 um (2D, h = 100 nm, plane stress, thickness 200 nm) / 2 um (3D, 200 x
# 100 nm, bending across the 100 nm), Si3N4-like E 250 GPa, nu 0.23, rho 3100, mode 1. Reference: the single-mode
# Galerkin cubic coefficient of the immovable-end Euler-Bernoulli beam, alpha = E A (int phi'^2 dx)^2 / (2 L) with the
# clamped mode phi = cosh bx - cos bx - s (sinh bx - sin bx), b L = 4.730040744862704, s = (cosh bL - cos bL) / (sinh bL
# - sin bL), phi(L / 2) = 1 (the stretching is axially quasi-static: that is what the condensation keeps); A = h x
# thickness (2D) or w h. The beam is point-symmetric, so beta ~ 0. alpha is compared after renormalising the measured
# mode to the reference's: the solver scales it to a peak nodal |u| of 1, which is not the centre-line midspan
# deflection (3D: anticlastic curvature lifts the width edges ~0.5 %, and alpha ~ norm^4), so the check uses
# alpha (m_ref / m)^2, invariant to the mode's scale (m ~ norm^2, alpha ~ norm^4; rotary inertia moves m by
# ~(h / L)^2 / 10 only). Left: Timoshenko shear and continuum terms of the shape, ~(h / L)^2 x a few (~1 % in 3D at
# L / h = 20, ~0.3 % in 2D at 40), and P2 with two elements over h (2D) / one (3D). Tolerances: that alpha 3e-2, m 2e-2
# against rho A int phi^2 (it carries the normalisation, ~1 % in 3D), the closed-form items 1e-9.
# The 3D beam also has kerr_coefficients of mode 1: the perturbative kappa (own mode dynamic, the complement statically
# condensed) is the implicit condensation's backbone 3 alpha / (8 k) - 5 beta^2 / (12 k^2) of the same mode and
# normalisation; the fit (q^4, q^5 nuisance terms over samples at nonlinear share 0.1) leaves ~1e-3: tolerance 5e-3.
# modal_mass equals the Duffing table's (the same mode, M and normalisation) and shift_per_energy = 2 kappa / (omega m)
# to round-off.
_BEAM_2D = (4.0 * UM, 0.1 * UM)
_BEAM_3D = (2.0 * UM, 0.2 * UM, 0.1 * UM)   # L, w (y), h (z): mode 1 bends along z
_BEAM_THICKNESS = 0.2 * UM
_BEAM_CELL = 0.05 * UM
_BEAM_3D_CELL = 0.1 * UM
_BEAM_MATERIAL = (250e9, 0.23, 3100.0)
_BEAM_ROOT = 4.730040744862704   # b L of the first clamped-clamped mode
_QUALITY = 1e4
_DRIVE_OVER_CRITICAL = 3.0
_ALPHA_TOLERANCE = 3e-2
_MASS_TOLERANCE = 2e-2
_EXACT_TOLERANCE = 1e-9
_LINEAR_STIFFNESS_TOLERANCE = 1e-5   # the pinned k = omega0^2 m against the small-load pair
_RESIDUAL_TOLERANCE = 1e-3
_QUADRATIC_SHARE_TOLERANCE = 5e-2    # |beta| / (|alpha| q_max) of a point-symmetric beam
_KERR_BACKBONE_TOLERANCE = 5e-3      # perturbative kappa against the fitted backbone
_KERR_MASS_TOLERANCE = 1e-9          # the same mode, M and normalisation
_KERR_SHIFT_TOLERANCE = 1e-12        # identity of the table's own columns
_NONLINEAR_SETTINGS = {'geometric_nonlinearity': True, 'nonlinear_tolerance': 1e-10, 'nonlinear_max_iterations': 30,
                       'discretization': 'quadratic'}


def _clamped_integrals(length):
    """(int phi^2, int phi'^2, int phi''^2) dx of the first clamped-clamped mode with phi(L / 2) = 1 (trapezoid on
    20001 points of the closed-form derivatives)."""
    beta = _BEAM_ROOT / length
    root = _BEAM_ROOT
    sigma = (math.cosh(root) - math.cos(root)) / (math.sinh(root) - math.sin(root))
    x = np.linspace(0.0, length, 20001)
    bx = beta * x

    def shape(z):
        return np.cosh(z) - np.cos(z) - sigma * (np.sinh(z) - np.sin(z))

    scale = float(shape(np.array(0.5 * root)))
    phi = shape(bx) / scale
    slope = beta * (np.sinh(bx) + np.sin(bx) - sigma * (np.cosh(bx) - np.cos(bx))) / scale
    curvature = beta ** 2 * (np.cosh(bx) + np.cos(bx) - sigma * (np.sinh(bx) + np.sin(bx))) / scale
    step = x[1] - x[0]

    def integral(values):
        return float(step * (np.sum(values) - 0.5 * (values[0] + values[-1])))

    return integral(phi ** 2), integral(slope ** 2), integral(curvature ** 2)


def _beam_reference(length, area, inertia):
    """(m, k, alpha) of the Euler-Bernoulli clamped-clamped beam's first mode (phi(L / 2) = 1)."""
    youngs_modulus, _, density = _BEAM_MATERIAL
    mass_integral, slope_integral, curvature_integral = _clamped_integrals(length)
    return (density * area * mass_integral, youngs_modulus * inertia * curvature_integral,
            youngs_modulus * area * slope_integral ** 2 / (2.0 * length))


def _drive_force(stiffness, cubic):
    """_DRIVE_OVER_CRITICAL x the Euler-Bernoulli critical drive k a_c / Q (a_c = 2 / sqrt(3 sqrt 3 Q kappa))."""
    kappa = 3.0 * cubic / (8.0 * stiffness)
    return _DRIVE_OVER_CRITICAL * stiffness * 2.0 / math.sqrt(3.0 * math.sqrt(3.0) * _QUALITY * kappa) / _QUALITY


def _beam_features(drive_force):
    return [FeatureSpec('left', 'fixed', ['x_lo']), FeatureSpec('right', 'fixed', ['x_hi']),
            FeatureSpec('duffing', 'duffing_coefficients', [], {'mode_numbers': [1.0], 'quality_factor': _QUALITY}),
            FeatureSpec('response', 'duffing_response', [], {'drive_force': drive_force})]


def _beam_2d_reference():
    length, height = _BEAM_2D
    area = height * _BEAM_THICKNESS
    return _beam_reference(length, area, _BEAM_THICKNESS * height ** 3 / 12.0)


def _beam_2d_spec(features=None, study=EIGENFREQUENCY_STUDY, triangles=True, **settings):
    """The 2D beam model (+ physics settings); features None = the case's."""
    length, height = _BEAM_2D
    youngs_modulus, poisson_ratio, density = _BEAM_MATERIAL
    _, stiffness, cubic = _beam_2d_reference()
    material = {'youngs_modulus': youngs_modulus, 'poisson_ratio': poisson_ratio, 'rho': density}
    return ModelSpec(
        title='Self-test: Duffing coefficients of a clamped-clamped beam on triangles',
        domain=DomainSpec(size_x=length, size_y=height),
        materials=[MaterialSpec('beam', properties=material, selection=['all'])],
        physics=[PhysicsSpec(_SOLID, _SOLID_TYPE, settings={**_NONLINEAR_SETTINGS, 'out_of_plane': 'plane_stress',
                                                            'thickness': _BEAM_THICKNESS, **settings},
                             features=_beam_features(_drive_force(stiffness, cubic)) if features is None
                             else features)],
        meshes=[MeshSpec(name='triangles' if triangles else 'cells', kind=TRIANGLE_MESH if triangles else TENSOR_MESH,
                         mode='uniform', dx=_BEAM_CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=study, settings={'n_resonances': 2} if study == EIGENFREQUENCY_STUDY else {}))


def _beam_3d_reference():
    length, width, height = _BEAM_3D
    return _beam_reference(length, width * height, width * height ** 3 / 12.0)


def _beam_3d_specs():
    from .selftests_fem3d import _solid_spec
    youngs_modulus, poisson_ratio, density = _BEAM_MATERIAL
    _, stiffness, cubic = _beam_3d_reference()
    material = {'youngs_modulus': youngs_modulus, 'poisson_ratio': poisson_ratio, 'rho': density}
    kerr = FeatureSpec('kerr', 'kerr_coefficients', [], {'mode_numbers': [1.0], 'cross_terms': False})
    return {'beam': _solid_spec('Self-test: Duffing and Kerr coefficients of a clamped-clamped beam on tetrahedra',
                                _BEAM_3D, [MaterialSpec('beam', properties=material, selection=['all'])],
                                _beam_features(_drive_force(stiffness, cubic)) + [kerr], cell=_BEAM_3D_CELL,
                                study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2}),
                                settings=dict(_NONLINEAR_SETTINGS))}


def _beam_errors(results, reference, units):
    """(errors, tolerances, details) of one beam run: alpha (renormalised by the modal mass to the reference's mode
    scale) and m against the Galerkin reference, beta ~ 0, the fit
    residual and k check, kappa / critical_amplitude against their closed forms of the table's own k, beta, alpha, the
    units, and the response: backbone, peak F Q / k at f0 (1 + kappa a_p^2), bistable above F_c."""
    from .duffing import backbone_coefficient, backbone_frequencies, critical_amplitude
    mass_expected, _, cubic_expected = reference
    table = results.result(_SOLID, 'duffing')
    row = dict(zip(table['columns'], table['rows'][0]))
    stiffness, quadratic, cubic = row['modal_stiffness'], row['quadratic_coefficient'], row['cubic_coefficient']
    kappa = backbone_coefficient(stiffness, quadratic, cubic)
    largest = max(abs(row['amplitude_min']), abs(row['amplitude_max']))
    normalisation = row['modal_mass'] / mass_expected   # (measured peak scale / centre-line scale)^-2
    errors = {'alpha (m_ref / m)^2 vs Galerkin': abs(cubic / normalisation ** 2 / cubic_expected - 1.0),
              'modal mass vs rho A int phi^2': abs(row['modal_mass'] / mass_expected - 1.0),
              'beta share': abs(quadratic) / (abs(cubic) * largest),
              'fit residual': row['fit_residual'],
              'k check': abs(row['linear_stiffness_error']),
              'kappa closed form': abs(row['backbone_coefficient'] / kappa - 1.0),
              'critical amplitude': abs(row['critical_amplitude'] / critical_amplitude(kappa, _QUALITY) - 1.0),
              'hardening': 0.0 if row['nonlinearity'] == 'hardening' and row['resonance_number'] == 1 else math.inf,
              'units': 0.0 if list(table['units'][2:6]) == units else math.inf}
    tolerances = {'alpha (m_ref / m)^2 vs Galerkin': _ALPHA_TOLERANCE, 'modal mass vs rho A int phi^2': _MASS_TOLERANCE,
                  'beta share': _QUADRATIC_SHARE_TOLERANCE, 'fit residual': _RESIDUAL_TOLERANCE,
                  'k check': _LINEAR_STIFFNESS_TOLERANCE, 'kappa closed form': _EXACT_TOLERANCE,
                  'critical amplitude': _EXACT_TOLERANCE, 'hardening': 1.0, 'units': 1.0}
    response = results.result(_SOLID, 'response')
    drive = response['drive_force']
    peak = drive * _QUALITY / stiffness
    upper = np.asarray(response['series']['response_upper'], dtype=np.float64)
    at_peak = int(np.nanargmax(upper))
    backbone = np.asarray(response['series']['backbone'], dtype=np.float64)
    errors.update({
        'peak F Q / k': abs(float(upper[at_peak]) / peak - 1.0),
        'peak frequency': abs(float(response['x'][at_peak]) / (row['frequency'] * (1.0 + kappa * peak ** 2)) - 1.0),
        'backbone': float(np.max(np.abs(np.asarray(response['series_x']['backbone'])
                                        / backbone_frequencies(row['frequency'], kappa, backbone) - 1.0))),
        'bistable above F_c': 0.0 if response['bistable'] and drive > response['critical_drive_force'] else math.inf})
    tolerances.update({'peak F Q / k': _EXACT_TOLERANCE, 'peak frequency': _EXACT_TOLERANCE,
                       'backbone': _EXACT_TOLERANCE, 'bistable above F_c': 1.0})
    details = {'row': row, 'alpha_expected': cubic_expected, 'mass_expected': mass_expected,
               'alpha_raw_ratio': cubic / cubic_expected, 'mass_ratio': normalisation, 'kappa': kappa,
               'peak_amplitude': peak, 'drive_force': drive}
    return errors, tolerances, details


def _check_beam_2d(results_by_name):
    errors, tolerances, details = _beam_errors(results_by_name['beam'], _beam_2d_reference(),
                                               ['kg', 'N/m', 'N/m^2', 'N/m^3'])
    return scaled_worst_result(errors, tolerances, **details)


def _add_kerr_errors(results, duffing_row, errors, tolerances, details):
    """Adds the kerr_coefficients self row of mode 1 against the Duffing table's row and its own identities."""
    table = results.result(_SOLID, 'kerr')
    row = dict(zip(table['columns'], table['rows'][0]))
    omega = 2.0 * math.pi * row['frequency']
    self_row = row['resonance_number'] == 1 and row['partner'] == 1
    units = list(table['units'][5:10]) == ['1/m^2', 'rad/(s J)', '1/(W m)', 'kg', 'J/m^2']
    errors.update({
        'Kerr kappa vs ICE backbone': abs(row['kerr_coefficient'] / duffing_row['backbone_coefficient'] - 1.0),
        'Kerr modal mass vs Duffing table': abs(row['modal_mass'] / duffing_row['modal_mass'] - 1.0),
        'shift_per_energy = 2 kappa / (omega m)': abs(row['shift_per_energy'] * omega * row['modal_mass']
                                                      / (2.0 * row['kerr_coefficient']) - 1.0),
        'Kerr self row': 0.0 if self_row else math.inf, 'Kerr units': 0.0 if units else math.inf})
    tolerances.update({
        'Kerr kappa vs ICE backbone': _KERR_BACKBONE_TOLERANCE,
        'Kerr modal mass vs Duffing table': _KERR_MASS_TOLERANCE,
        'shift_per_energy = 2 kappa / (omega m)': _KERR_SHIFT_TOLERANCE, 'Kerr self row': 1.0, 'Kerr units': 1.0})
    details.update(kerr=row, kerr_warnings=table.get('warnings'))


def _check_beam_3d(results_by_name):
    results = results_by_name['beam']
    errors, tolerances, details = _beam_errors(results, _beam_3d_reference(), ['kg', 'N/m', 'N/m^2', 'N/m^3'])
    _add_kerr_errors(results, details['row'], errors, tolerances, details)
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_duffing_refusals (validation only): duffing_coefficients without geometric_nonlinearity, on a tensor
# mesh, with a mechanical_loss_factor (complex modes), on a free body, asking a mode beyond n_resonances; a
# duffing_response drive without quality_factor; outside the eigenfrequency study a warning.
def _check_refusals(_):
    from ...model.validate import validate
    supports = [FeatureSpec('left', 'fixed', ['x_lo']), FeatureSpec('right', 'fixed', ['x_hi'])]

    def coefficients(**params):
        return FeatureSpec('duffing', 'duffing_coefficients', [], {'mode_numbers': [1.0], **params})

    lossy = _beam_2d_spec()
    lossy.materials[0].properties['mechanical_loss_factor'] = 1e-3
    checks = {
        'without geometric_nonlinearity': (_beam_2d_spec(geometric_nonlinearity=False),
                                           'error', 'needs geometric_nonlinearity on'),
        'tensor mesh': (_beam_2d_spec(triangles=False), 'error', 'does not work on a'),
        'loss factor': (lossy, 'error', 'needs real modes'),
        'free body': (_beam_2d_spec(features=[coefficients()], target_frequency=1e6), 'error',
                      'a free body (no support)'),
        'mode beyond n_resonances': (_beam_2d_spec(features=supports + [coefficients(mode_numbers=[3.0])]), 'error',
                                     'exceeds the 2 resonance(s)'),
        'drive without Q': (_beam_2d_spec(features=supports + [
            coefficients(), FeatureSpec('response', 'duffing_response', [], {'drive_force': 1.0})]), 'error',
            'drive_force needs the quality_factor'),
        'stationary study': (_beam_2d_spec(study=STATIONARY_STUDY), 'warning', 'is solved only by an eigenfrequency'),
    }
    errors, tolerances, found = {}, {}, {}
    for name, (spec, level, text) in checks.items():
        issues = validate(spec)
        found[name] = [issue.message for issue in issues if issue.level == level and text in issue.message]
        errors[name], tolerances[name] = (0.0 if found[name] else math.inf), 1.0
    return scaled_worst_result(errors, tolerances, found=found)


DUFFING_CASES = (
    SelfTestCase(
        name='duffing_unit',
        label='Duffing models of solid modes: fits, backbone, critical amplitude and driven response (unit)',
        description=('CPU, no model (duffing.py): modal_force_fit (k pinned, beta, alpha, q^4 / q^5 nuisance) and '
                     f'pinned_duffing_fit recover exact polynomial samples within {_FIT_TOLERANCE:g}; sample_mode + '
                     'fit_mode on a 1-DOF warm-started Newton solver recover beta / alpha (x depth 2) within '
                     f'{_SAMPLE_TOLERANCE:g} and k_lin = k within {_K_LIN_TOLERANCE:g}, its largest share in the '
                     'accepted band; backbone_coefficient '
                     '3 alpha / (8 k) - 5 beta^2 / (12 k^2) against the period of an RK4 free oscillation (hardening '
                     f'and softening with beta, a = 0.02) within {_KAPPA_TOLERANCE:g}; the response cubic roots solve '
                     f'their equation within {_ROOT_TOLERANCE:g}, three roots appear between {1 - _CRITICAL_MARGIN:g} '
                     f'and {1 + _CRITICAL_MARGIN:g} g_c and driven_response turns bistable between the same multiples '
                     'of critical_drive_force; its peak is F Q / k at f0 (1 + kappa a_p^2) and critical_amplitude = 2 / '
                     f'sqrt(3 sqrt 3 Q kappa) within {_PEAK_TOLERANCE:g}; at a peak shift of 2 the peak stays F Q / k '
                     f'at 3 f0 within {_EXTRAPOLATED_TOLERANCE:g}, a softening drive past 0 Hz starts at a^2 |kappa| '
                     f'= 1 within {_ZERO_FREQUENCY_TOLERANCE:g} without a peak frequency and warns once; kappa = 0 '
                     f'gives the exact linear response within {_LINEAR_RESPONSE_TOLERANCE:g} (the near-resonance '
                     'model, Q = 1e4). measured = error in tolerance units, tolerance 1.'),
        specs=dict, check=_check_unit),
    SelfTestCase(
        name='solid_fem_duffing_beam',
        label='Solid mechanics on triangles: Duffing coefficients of a clamped-clamped beam (implicit condensation)',
        description=('A stress-free clamped-clamped beam (L 4 um, h 100 nm, plane stress, thickness 200 nm, E 250 GPa, '
                     'nu 0.23, rho 3100; Fixed end faces; P2 triangles of 50 nm, CPU), eigenfrequency study with '
                     'geometric_nonlinearity and duffing_coefficients of mode 1 (Q 1e4) plus a duffing_response at '
                     f'{_DRIVE_OVER_CRITICAL:g} x the critical drive: the fitted alpha, renormalised to the reference '
                     'mode scale by (m_ref / m)^2 (the solver scales the mode to a peak nodal |u| of 1), against the '
                     'single-mode Galerkin E A (int phi\'^2)^2 / (2 L) of the clamped Euler-Bernoulli mode (A = h x '
                     f'thickness; shear and continuum terms leave ~0.3 %) within {_ALPHA_TOLERANCE:g}, the modal mass '
                     f'against rho A int phi^2 within '
                     f'{_MASS_TOLERANCE:g}, |beta| / (alpha q_max) within {_QUADRATIC_SHARE_TOLERANCE:g} (point '
                     f'symmetry), fit residual within {_RESIDUAL_TOLERANCE:g}, k_lin / k - 1 within '
                     f'{_LINEAR_STIFFNESS_TOLERANCE:g}, the thickness-scaled units, kappa and critical_amplitude '
                     'against their closed forms, the backbone, the response peak F Q / k at f0 (1 + kappa a_p^2) '
                     f'within {_EXACT_TOLERANCE:g}, and a bistable response. measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=lambda: {'beam': _beam_2d_spec()}, check=_check_beam_2d),
    SelfTestCase(
        name='solid_duffing_refusals',
        label='Solid mechanics: validation of the Duffing coefficient features',
        description=('Validation only (triangle beam of solid_fem_duffing_beam): duffing_coefficients is an error '
                     'without geometric_nonlinearity, on a tensor mesh, with a mechanical_loss_factor (complex modes), '
                     'on a free body (target_frequency > 0, no support) and for a mode beyond n_resonances; '
                     'duffing_response with a drive_force but no quality_factor is an error; a stationary study warns '
                     'that the result is missing. measured = error in tolerance units, tolerance 1.'),
        specs=dict, check=_check_refusals),
)

DUFFING_3D_CASES = (
    SelfTestCase(
        name='solid_fem3d_duffing_beam',
        label='Solid mechanics 3D on tetrahedra: Duffing and Kerr coefficients of a clamped-clamped beam',
        description=('A stress-free clamped-clamped beam (L 2 um, 200 x 100 nm, E 250 GPa, nu 0.23, rho 3100; Fixed '
                     'end faces; builtin P2 tetrahedra of 100 nm, CPU), eigenfrequency study with geometric_nonlinearity '
                     'and duffing_coefficients of mode 1 (bending across the 100 nm, Q 1e4) plus a duffing_response '
                     f'at {_DRIVE_OVER_CRITICAL:g} x the critical drive: alpha renormalised by (m_ref / m)^2 against '
                     f"the single-mode Galerkin E A (int phi'^2)^2 / (2 L) (A = w h) within {_ALPHA_TOLERANCE:g} (the "
                     'renormalisation removes the anticlastic lift of the peak node, ~0.5 % in scale, ~2 % in alpha; '
                     'Timoshenko shear and continuum terms leave ~1 % at L / h = 20), the modal mass within '
                     f'{_MASS_TOLERANCE:g} (it carries that scale), and the items of solid_fem_duffing_beam. '
                     'kerr_coefficients of the same mode: the perturbative kappa (Green-Lagrange cubic / quartic forms, '
                     'own mode dynamic, complement statically condensed) against the fitted backbone within '
                     f'{_KERR_BACKBONE_TOLERANCE:g}, modal_mass against the Duffing table within '
                     f'{_KERR_MASS_TOLERANCE:g}, shift_per_energy = 2 kappa / (omega m) within '
                     f'{_KERR_SHIFT_TOLERANCE:g}, the units. measured = error in tolerance units, tolerance 1.'),
        specs=_beam_3d_specs, check=_check_beam_3d),
)
