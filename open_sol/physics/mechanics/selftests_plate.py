"""Self-tests of the plate type (definition_plate registers them): a simply supported square plate under a uniform
pressure against the Navier series of the Reissner-Mindlin plate (hard support: Kirchhoff + the shear term, thin and
thick), a clamped square plate against the Kirchhoff coefficient 0.00126532 q a^4 / D, the support force balance, and
the first frequencies of a thin simply supported plate against the Kirchhoff modes. MITC3 is first order in the
moments: the tolerances are first estimates for a = 1 m on 32 x 32 cells."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

_PHYSICS = 'plate'
_TYPE = 'plate'   # = definition_plate.PLATE_TYPE_NAME (selftests import no definition)
_SIDE = 1.0
_CELLS = 32
_YOUNGS, _POISSON, _RHO = (float32_value(value) for value in (70e9, 0.3, 2700.0))
_PRESSURE = 1e3
_KAPPA = 5.0 / 6.0
_THIN, _THICK = 0.01, 0.1
_FACES = ['x_lo', 'x_hi', 'y_lo', 'y_hi']
_NAVIER_TOLERANCE = 2e-2
_CLAMPED_COEFFICIENT = 0.00126532   # w_centre D / (q a^4), clamped square Kirchhoff plate
_CLAMPED_TOLERANCE = 3e-2
_BALANCE_TOLERANCE = 1e-9
_MODE_TOLERANCE = 3e-2


def _spec(title, thickness, support, study, features=()):
    """A square plate a x a, aluminium, uniform triangles a / _CELLS, a centre point, cpu backend."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=_SIDE, size_y=_SIDE),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5 * _SIDE, 'y': 0.5 * _SIDE})],
        materials=[MaterialSpec('aluminium', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                         'rho': _RHO}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings={'thickness': thickness, 'shear_correction': _KAPPA},
                             features=[FeatureSpec('edges', support, list(_FACES)), *features])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SIDE / _CELLS)],
        solver_defaults=cpu_defaults(), study=study)


def _flexural(thickness) -> float:
    return _YOUNGS * thickness ** 3 / (12.0 * (1.0 - _POISSON ** 2))


def navier_mindlin_centre(thickness, terms=399) -> float:
    """Centre deflection of the hard simply supported square Mindlin plate under q: sum over odd m, n of 16 q / (pi^2
    m n) [1 / (D K^2) + 1 / (kappa G h K)] sin(m pi / 2) sin(n pi / 2), K = pi^2 (m^2 + n^2) / a^2."""
    odd = np.arange(1, terms + 1, 2, dtype=np.float64)
    m, n = np.meshgrid(odd, odd, indexing='ij')
    wave = math.pi ** 2 * (m ** 2 + n ** 2) / _SIDE ** 2
    shear = _KAPPA * _YOUNGS / (2.0 * (1.0 + _POISSON)) * thickness
    signs = np.sin(m * math.pi / 2.0) * np.sin(n * math.pi / 2.0)
    coefficients = 16.0 * _PRESSURE / (math.pi ** 2 * m * n)
    return float(np.sum(coefficients * signs * (1.0 / (_flexural(thickness) * wave ** 2) + 1.0 / (shear * wave))))


# ---- plate_square_static: hard simply supported thin (a / h = 100) and thick (a / h = 10) plates and a clamped thin
# plate under q = 1 kPa: the centre deflection (probe), and the total support force -q a^2 (exact balance).
def _static_specs():
    stationary = StudySpec(type=STATIONARY_STUDY)
    features = [FeatureSpec('load', 'pressure', ['all'], {'pressure': _PRESSURE}),
                FeatureSpec('w_centre', 'plate_probe', ['centre'], {'component': 'w'})]
    return {'thin': _spec('Mindlin plate, simply supported, a / h = 100', _THIN, 'simply_supported', stationary,
                          features),
            'thick': _spec('Mindlin plate, simply supported, a / h = 10', _THICK, 'simply_supported', stationary,
                           features),
            'clamped': _spec('Mindlin plate, clamped, a / h = 100', _THIN, 'clamped', stationary, features)}


def _centre(results) -> float:
    return float(np.asarray(results.result(_PHYSICS, 'w_centre')['values'], dtype=np.float64)[-1])


def _check_static(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for name, thickness in (('thin', _THIN), ('thick', _THICK)):
        expected = navier_mindlin_centre(thickness)
        measured = _centre(results_by_name[name])
        errors[f'{name} w_centre'] = abs(measured / expected - 1.0)
        tolerances[f'{name} w_centre'] = _NAVIER_TOLERANCE
        details[name] = (measured, expected)
    expected = _CLAMPED_COEFFICIENT * _PRESSURE * _SIDE ** 4 / _flexural(_THIN)
    measured = _centre(results_by_name['clamped'])
    errors['clamped w_centre'], tolerances['clamped w_centre'] = abs(measured / expected - 1.0), _CLAMPED_TOLERANCE
    details['clamped'] = (measured, expected)
    for name in ('thin', 'thick', 'clamped'):
        force = float(results_by_name[name].result(_PHYSICS, 'edges')['F_z'])
        errors[f'{name} balance'] = abs(force / (-_PRESSURE * _SIDE ** 2) - 1.0)
        tolerances[f'{name} balance'] = _BALANCE_TOLERANCE
    return scaled_worst_result(errors, tolerances, values=details)


# ---- plate_square_modes: thin (a / h = 100) hard simply supported plate, three modes: f_11 and the pair f_12 = f_21 =
# 2.5 f_11 against the Kirchhoff omega_mn = pi^2 (m^2 + n^2) / a^2 sqrt(D / (rho h)) (the Mindlin shift is ~4e-4).
def _modes_specs():
    return {'modes': _spec('Mindlin plate, simply supported square, modes', _THIN, 'simply_supported',
                           StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 3}),
                           [FeatureSpec('modes', 'resonance_table')])}


def _check_modes(results_by_name):
    base = math.sqrt(_flexural(_THIN) / (_RHO * _THIN)) * math.pi / (2.0 * _SIDE ** 2)   # f_11 / 2
    expected = [2.0 * base, 5.0 * base, 5.0 * base]
    rows = results_by_name['modes'].result(_PHYSICS, 'modes')['rows']
    if len(rows) < 3:
        raise ValueError(f'expected 3 plate modes, got {len(rows)}')
    measured = sorted(float(row[1]) for row in rows)[:3]
    errors = {f'f_{index}': abs(value / reference - 1.0)
              for index, (value, reference) in enumerate(zip(measured, expected), start=1)}
    return scaled_worst_result(errors, {name: _MODE_TOLERANCE for name in errors}, frequency_expected=expected,
                               frequency_measured=measured)


PLATE_CASES = (
    SelfTestCase(
        name='plate_square_static',
        label='Plate: square plate under pressure (Navier Mindlin series, clamped Kirchhoff coefficient)',
        description=('Hard simply supported square plates (a / h = 100 and 10) and a clamped one (a / h = 100) under a '
                     'uniform pressure, MITC3 on 32 x 32 cells: centre deflection against the Mindlin Navier series '
                     f'({_NAVIER_TOLERANCE:g}) and 0.00126532 q a^4 / D ({_CLAMPED_TOLERANCE:g}), support force '
                     f'balance ({_BALANCE_TOLERANCE:g}). measured = error in tolerance units, tolerance 1.'),
        specs=_static_specs, check=_check_static),
    SelfTestCase(
        name='plate_square_modes',
        label='Plate: simply supported square plate frequencies',
        description=('A thin hard simply supported square plate (a / h = 100, MITC3 on 32 x 32 cells): f_11, f_12 and '
                     f'f_21 against the Kirchhoff plate formula, within {_MODE_TOLERANCE:g}. measured = error in '
                     'tolerance units, tolerance 1.'),
        specs=_modes_specs, check=_check_modes),
)
