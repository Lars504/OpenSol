"""Self-tests of the pressure_acoustics thermoviscous losses (narrow_region, thermoviscous_boundary_layer,
fluid_attenuation): a closed duct driven by a held pressure against p0 cos(k_eff (L - x)) / cos(k_eff L) with k_eff from
closed forms coded here independently of physics/acoustics/thermoviscous.py (Stinson slit / tube, the double series of
the rectangle, the boundary-layer wide-slit limit, Stokes-Kirchhoff attenuation); the boundary layer again on
tetrahedra (a slit and a square duct: Kirchhoff's wide-duct limit with the perimeter / area ratio)."""
import cmath
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import max_relative_error
from ...model.spec import (DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec,
                           StudySpec)
from .selftests_harmonic import _graded, _probe_values, _probes

TYPE_NAME = 'pressure_acoustics'
PHYSICS = 'pressure_acoustics'
_RHO, _C = 1.2, 343.0
_MU, _KAPPA, _CP, _GAMMA = 1.814e-5, 0.0257, 1005.0, 1.4   # the feature defaults (air)
_LENGTH = 0.2           # m, x_lo held at _P0, x_hi sound hard
_WIDTH = 0.002          # m, drawn duct width (the slit gap of the boundary-layer run)
_ELEMENT = 0.001        # m, P2
_FREQUENCY = 500.0      # Hz: delta_v = 0.098 mm
_P0 = 1.0               # Pa
_SLIT_GAP = 5e-4        # m
_TUBE_RADIUS = 5e-4     # m
_RECTANGLE = (5e-4, 1e-3)   # m
_ATTENUATION_VISCOSITY = 0.85   # Pa s: omega D / c^2 ~ 0.05 at _FREQUENCY (a visible decay; kappa 0, mu_B 0)
_PROBE_X = tuple(0.02 * index for index in range(1, 10))
_TOLERANCE = 2e-3       # relative to max |p| of the closed form
_RECTANGLE_TERMS = 300  # odd m, n of the double series reference


def _omega():
    return 2.0 * math.pi * _FREQUENCY


def _slit(z):
    return math.tan(0.5 * z) / (0.5 * z) if isinstance(z, float) else cmath.tan(0.5 * z) / (0.5 * z)


def _field_function(shape, k):
    """F(k) of a cross-section (independent forms: closed slit / tube, the double series of the rectangle)."""
    from scipy.special import jv
    if shape == 'slit':
        return _slit(k * _SLIT_GAP)
    if shape == 'circular':
        z = k * _TUBE_RADIUS
        return complex(2.0 * jv(1, z) / (z * jv(0, z)))
    a, b = _RECTANGLE
    m = 2.0 * np.arange(_RECTANGLE_TERMS)[:, None] + 1.0
    n = 2.0 * np.arange(_RECTANGLE_TERMS)[None, :] + 1.0
    eigen = (m * math.pi / a) ** 2 + (n * math.pi / b) ** 2
    return complex(1.0 - (64.0 / math.pi ** 4) * np.sum(k * k / (m * m * n * n * (k * k - eigen))))


def _narrow_wavenumber(shape):
    """k_eff = omega sqrt(rho_eff / K_eff) of the LRF duct (exp(+j omega t))."""
    omega = _omega()
    k_v = cmath.sqrt(-1j * omega * _RHO / _MU)
    k_t = cmath.sqrt(-1j * omega * _RHO * _CP / _KAPPA)
    rho_eff = _RHO / (1.0 - _field_function(shape, k_v))
    modulus = _RHO * _C * _C / (1.0 + (_GAMMA - 1.0) * _field_function(shape, k_t))
    return omega * cmath.sqrt(rho_eff / modulus)


def _layer_wavenumber(ratio=2.0 / _WIDTH):
    """Boundary-layer duct of perimeter / area `ratio` (the slit of gap _WIDTH: 2 / h): k^2 (1 + (gamma - 1) ratio /
    lambda_t) / (1 - ratio / lambda_v) (Kirchhoff's wide-duct limit)."""
    omega = _omega()
    lambda_v = (1.0 + 1j) / math.sqrt(2.0 * _MU / (omega * _RHO))
    lambda_t = (1.0 + 1j) / math.sqrt(2.0 * _KAPPA / (omega * _RHO * _CP))
    k = omega / _C
    return k * cmath.sqrt((1.0 + (_GAMMA - 1.0) * ratio / lambda_t) / (1.0 - ratio / lambda_v))


def _attenuation_wavenumber():
    omega = _omega()
    diffusivity = (4.0 / 3.0) * _ATTENUATION_VISCOSITY / _RHO
    return omega / cmath.sqrt(_C * _C + 1j * omega * diffusivity)


_RUNS = {
    'slit': ('narrow_region', {'duct_shape': 'slit', 'gap': _SLIT_GAP}, ['all']),
    'circular': ('narrow_region', {'duct_shape': 'circular', 'radius': _TUBE_RADIUS}, ['all']),
    'rectangular': ('narrow_region', {'duct_shape': 'rectangular', 'width': _RECTANGLE[0], 'height': _RECTANGLE[1]},
                    ['all']),
    'boundary_layer': ('thermoviscous_boundary_layer', {}, ['y_lo', 'y_hi']),
    'attenuation': ('fluid_attenuation', {'dynamic_viscosity': _ATTENUATION_VISCOSITY, 'thermal_conductivity': 0.0,
                                          'bulk_viscosity': 0.0}, ['all']),
}


def _expected_wavenumber(run):
    if run == 'boundary_layer':
        return _layer_wavenumber()
    if run == 'attenuation':
        return _attenuation_wavenumber()
    return _narrow_wavenumber(run)


def _spec(run):
    feature_type, params, selection = _RUNS[run]
    geometry, probes = _probes([(x, 0.5 * _WIDTH) for x in _PROBE_X])
    features = [FeatureSpec('drive', 'prescribed_pressure', ['x_lo'], {'pressure': _P0}),
                FeatureSpec('loss', feature_type, list(selection), dict(params))] + probes
    return ModelSpec(
        title=f'Self-test: thermoviscous duct ({run})', domain=DomainSpec(size_x=_LENGTH, size_y=_WIDTH),
        geometry=geometry, materials=[MaterialSpec('air', properties={'rho': _RHO, 'sound_speed': _C},
                                                   selection=['all'])],
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings={'discretization': 'quadratic'}, features=features)],
        meshes=[MeshSpec(name='fluid', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [_FREQUENCY]},
                        stored_fields=[f'{PHYSICS}.p_abs']))


def _specs():
    return {run: _spec(run) for run in _RUNS}


def _check(results_by_name):
    errors, tolerances, details = {}, {}, {}
    positions = np.array(_PROBE_X)
    for run, results in results_by_name.items():
        k = _expected_wavenumber(run)
        expected = _P0 * np.cos(k * (_LENGTH - positions)) / np.cos(k * _LENGTH)
        measured = _probe_values(results, len(positions))
        errors[run] = max_relative_error(measured, expected)
        tolerances[run] = _TOLERANCE
        details[run] = {'k_eff': [k.real, k.imag], 'measured_abs': np.abs(measured).tolist(),
                        'expected_abs': np.abs(expected).tolist()}
    return _graded(errors, tolerances, details)


_DESCRIPTION = (
    f'frequency_response at {_FREQUENCY:g} Hz of air (rho {_RHO:g}, c {_C:g}, mu {_MU:g}, kappa {_KAPPA:g}, c_p '
    f'{_CP:g}, gamma {_GAMMA:g}) in a {_LENGTH:g} m x {_WIDTH:g} m duct (P2 at {_ELEMENT:g} m), p0 = {_P0:g} Pa held on '
    'x_lo, x_hi sound hard: p = p0 cos(k_eff (L - x)) / cos(k_eff L) at x = 0.02 .. 0.18 m within '
    f'{_TOLERANCE:g} of the peak. Runs: narrow_region slit of gap {_SLIT_GAP:g} m, circular tube of radius '
    f'{_TUBE_RADIUS:g} m (Stinson closed forms, scipy jv) and rectangle {_RECTANGLE[0]:g} x {_RECTANGLE[1]:g} m (the '
    f'double series over odd m, n <= {2 * _RECTANGLE_TERMS - 1}): k_eff = omega sqrt(rho_eff / K_eff); '
    'thermoviscous_boundary_layer on y_lo / y_hi of the drawn duct against the wide-slit limit k^2 (1 + 2 (gamma - 1) '
    '/ (h lambda_t)) / (1 - 2 / (h lambda_v)) (exact for a slit up to exp(-h / delta)); fluid_attenuation with mu '
    f'{_ATTENUATION_VISCOSITY:g} Pa s (kappa 0, mu_B 0): k = omega / sqrt(c^2 + j omega (4/3) mu / rho). '
    'measured = error = the worst run in tolerance units, tolerance 1.')

# ---- pressure_acoustics_thermoviscous_duct_3d: thermoviscous_boundary_layer on tetrahedra, the duct _LENGTH x _WIDTH
# x _WIDTH (two P2 cells across): walls y_lo / y_hi (the slit: the 2D reference, z sound hard) or all four (a square
# duct, perimeter / area 4 / W; the corner terms of order (delta / W)^2 are outside the wide-duct model and the FEM
# alike); the tangential surface gradient on the wall faces carries the viscous term ----
_WALLS_3D = {'slit': ['y_lo', 'y_hi'], 'square': ['y_lo', 'y_hi', 'z_lo', 'z_hi']}
_RATIO_3D = {'slit': 2.0 / _WIDTH, 'square': 4.0 / _WIDTH}
_TOLERANCE_3D = 3e-3    # relative to max |p| (the 2D runs' bound, plus the coarser tetrahedra across the duct)


def _spec_3d(run):
    middle = 0.5 * _WIDTH
    geometry, probes = _probes([(x, middle, middle) for x in _PROBE_X])
    features = [FeatureSpec('drive', 'prescribed_pressure', ['x_lo'], {'pressure': _P0}),
                FeatureSpec('loss', 'thermoviscous_boundary_layer', list(_WALLS_3D[run]), {})] + probes
    return ModelSpec(
        title=f'Self-test: thermoviscous boundary-layer duct on tetrahedra ({run})',
        domain=DomainSpec(size_x=_LENGTH, size_y=_WIDTH, size_z=_WIDTH), geometry=geometry,
        materials=[MaterialSpec('air', properties={'rho': _RHO, 'sound_speed': _C}, selection=['all'])],
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings={'discretization': 'quadratic'}, features=features)],
        meshes=[MeshSpec(name='fluid', kind=TETRAHEDRON_MESH, mode='uniform', dx=_ELEMENT, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [_FREQUENCY]},
                        stored_fields=[f'{PHYSICS}.p_abs']))


def _check_3d(results_by_name):
    errors, tolerances, details = {}, {}, {}
    positions = np.array(_PROBE_X)
    for run, results in results_by_name.items():
        k = _layer_wavenumber(_RATIO_3D[run])
        expected = _P0 * np.cos(k * (_LENGTH - positions)) / np.cos(k * _LENGTH)
        measured = _probe_values(results, len(positions))
        errors[run] = max_relative_error(measured, expected)
        tolerances[run] = _TOLERANCE_3D
        details[run] = {'k_eff': [k.real, k.imag], 'measured_abs': np.abs(measured).tolist(),
                        'expected_abs': np.abs(expected).tolist()}
    return _graded(errors, tolerances, details)


_DESCRIPTION_3D = (
    f'frequency_response at {_FREQUENCY:g} Hz of air (as pressure_acoustics_thermoviscous_duct) in a {_LENGTH:g} m '
    f'duct of {_WIDTH:g} x {_WIDTH:g} m on builtin tetrahedra (P2 at {_ELEMENT:g} m), p0 = {_P0:g} Pa held on x_lo, '
    'x_hi sound hard, thermoviscous_boundary_layer on y_lo / y_hi (slit) or on all four side walls (square): p = p0 '
    'cos(k_eff (L - x)) / cos(k_eff L) with the Kirchhoff wide-duct k_eff^2 = k^2 (1 + (gamma - 1) (P / A) / lambda_t) '
    '/ (1 - (P / A) / lambda_v), P / A = 2 / W (slit, the 2D reference) or 4 / W (square), at x = 0.02 .. 0.18 m '
    f'within {_TOLERANCE_3D:g} of the peak. measured = error = the worst run in tolerance units, tolerance 1.')

THERMOVISCOUS_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_thermoviscous_duct',
        label='Pressure acoustics: thermoviscous narrow ducts, boundary layer and attenuation vs closed forms',
        description=_DESCRIPTION, specs=_specs, check=_check),
    SelfTestCase(
        name='pressure_acoustics_thermoviscous_duct_3d',
        label='Pressure acoustics on tetrahedra: thermoviscous boundary layer in a slit and a square duct',
        description=_DESCRIPTION_3D, specs=lambda: {run: _spec_3d(run) for run in _WALLS_3D}, check=_check_3d),
)
