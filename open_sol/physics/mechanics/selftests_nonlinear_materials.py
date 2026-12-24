"""Self-tests of the elasticity of the nonlinear solids (definition_nonlinear_solid registers them): elastic constants
that follow the temperature, at single points of every law that takes them (tangents, stress from the elastic strain
and the present moduli, closed temperature cycles, refusals) and in heated bars of a few P1 elements against closed
forms and a scalar plastic integration written here."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, no_runs, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS = 'structure'
_T_0 = 293.15                    # [K] = the default reference_temperature
_CELL = 0.5e-3                   # [m]
_SETTINGS = {'discretization': 'linear', 'tolerance': 1e-11, 'max_iterations': 30}


def _spec(title, size, settings, features, materials, duration, geometry=()):
    """One time-stepped nonlinear solid on builtin uniform elements of _CELL (3D when `size` has three entries)."""
    three_d = len(size) == 3
    mesh = MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform', dx=_CELL,
                    mesher='builtin')
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(**dict(zip(('size_x', 'size_y', 'size_z'), size))),
        geometry=list(geometry), materials=list(materials),
        physics=[PhysicsSpec(_PHYSICS, 'nonlinear_solid_3d' if three_d else 'nonlinear_solid',
                             settings={**_SETTINGS, **settings}, features=list(features))],
        meshes=[mesh], solver_defaults=cpu_defaults(),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}))


def _point(name, position):
    return GeometrySpec(name, 'point', dict(zip(('x', 'y', 'z'), position)))


def _probe(name, component, point='p'):
    return FeatureSpec(name, 'solid_probe', [point], {'component': component})


def _average(name, component, selection='all'):
    return FeatureSpec(name, 'solid_average', [selection], {'component': component})


def _series(results, name) -> tuple:
    series = results.result(_PHYSICS, name)
    return np.asarray(series['t'], dtype=np.float64), np.asarray(series['values'], dtype=np.float64)


# ---- nonlinear_solid_stiffness_points: MaterialPoints of one law at 6 points in both layouts of F, thermal strain, E, nu
# and (where the law has them) the other constants falling with T.
# 'tangent': a random step at T_1 (history), then the moduli of a second one ending at T_2 against central differences
# (chaboche: their symmetric part, its tangent is symmetrised by design).
# 'total stress' (small strain): sigma = lambda_2 tr(e) 1 + 2 G_2 e with e = eps - alpha dT_2 - eps_in of the trial
# history: the elastic strain times the present moduli.
# 'cycle': a small strain at T_0, then the same F at T_2 and again at T_0 (dt = 0: no flow): the stress of the start.
# 'library': the stiffness factor of the settings reaches a published law. refusals: viscoelastic, mooney_rivlin, a
# poisson_ratio beyond 0.5 and a stiffness factor <= 0 must raise.
_ELASTIC = (50e9, 0.35)
_ALPHA = (20e-6, 14e-6, 9e-6)
_STIFFNESS_SLOPE, _POISSON_SLOPE = -9e-4, 3e-4   # [1/K]
_CONSTANTS = {
    'linear_elastic': {}, 'neo_hookean': {},
    'j2_plasticity': {'yield_stress': 100e6, 'isotropic_hardening': 1e9, 'kinematic_hardening': 2e9},
    'norton_creep': {'creep_coefficient': 1e-26, 'creep_exponent': 3.0},
    'garofalo_creep': {'creep_coefficient': 1e-3, 'creep_exponent': 3.0, 'creep_reference_stress': 50e6},
    'chaboche_plasticity': {
        'yield_stress': 100e6, 'isotropic_hardening': 0.5e9, 'voce_stress': 60e6, 'voce_rate': 50.0,
        'kinematic_modulus_1': 40e9, 'kinematic_recovery_1': 800.0, 'kinematic_modulus_2': 10e9,
        'kinematic_recovery_2': 100.0, 'kinematic_modulus_3': 0.0, 'kinematic_recovery_3': 0.0}}
_POINT_COUNT = 6
_DIFFERENCE_STEP = 3e-8
_POINT_TOLERANCES = {'tangent': 1e-5, 'total stress': 1e-10, 'cycle': 1e-12}


def _line(slope):
    return lambda temperature: 1.0 + slope * (np.asarray(temperature) - _T_0)


def _law_points(model, constants, factors):
    from .material_points import MaterialGroup, MaterialPoints
    elements = np.arange(_POINT_COUNT)
    youngs, poisson = (np.full(_POINT_COUNT, value) for value in _ELASTIC)
    group = MaterialGroup(model, None, elements, youngs, poisson, constants, factors, f"law '{model}'")
    return MaterialPoints((group,), _POINT_COUNT, _T_0)


def _anand_constants() -> dict:
    from .inelastic_data import INELASTIC_DATA
    return dict(INELASTIC_DATA['sac305_anand'].constants)


def _inelastic_strain(history):
    for name in ('plastic_strain', 'creep_strain', 'viscoplastic_strain'):
        if name in history:
            return history[name]
    return 0.0


def _point_errors(model, constants, size, rng) -> dict:
    from . import constitutive
    factors = {'youngs_modulus_factor': _line(_STIFFNESS_SLOPE), 'poisson_ratio_factor': _line(_POISSON_SLOPE),
               'yield_stress_factor': _line(-1e-3), 'hardening_factor': _line(-2e-3),
               'creep_rate_factor': lambda temperature: np.exp(0.01 * (np.asarray(temperature) - _T_0))}
    points = _law_points(model, constants, factors)
    expansion = np.tile(_ALPHA, (_POINT_COUNT, 1))
    rises = np.linspace(20.0, 60.0, _POINT_COUNT), np.linspace(160.0, 80.0, _POINT_COUNT)
    none = np.zeros(_POINT_COUNT)
    first_step = points.step(1.0, none, rises[0], expansion)
    second_step = points.step(1.0, rises[0], rises[1], expansion)
    start = constitutive.identity(size, _POINT_COUNT)
    first = start + 0.01 * rng.uniform(-1.0, 1.0, start.shape)
    second = first + 0.01 * rng.uniform(-1.0, 1.0, start.shape)
    history = points.evaluate(first, points.initial_history(), first_step)[2]
    _, moduli, trial, cauchy = points.evaluate(second, history, second_step)
    difference = np.empty_like(moduli)
    for column in range(size):
        shift = np.zeros(size)
        shift[column] = _DIFFERENCE_STEP
        forward, backward = (points.evaluate(second + sign * shift, history, second_step)[0] for sign in (1.0, -1.0))
        difference[:, :, column] = (forward - backward) / (2.0 * _DIFFERENCE_STEP)
    if model == 'chaboche_plasticity':
        difference = 0.5 * (difference + np.swapaxes(difference, 1, 2))
    errors = {'tangent': float(np.abs(moduli - difference).max() / np.abs(moduli).max())}
    if model != 'neo_hookean':
        youngs = _ELASTIC[0] * (1.0 + _STIFFNESS_SLOPE * rises[1])
        poisson = _ELASTIC[1] * (1.0 + _POISSON_SLOPE * rises[1])
        shear = youngs / (2.0 * (1.0 + poisson))
        lame = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        gradient = np.zeros((_POINT_COUNT, 3, 3))
        pairs = constitutive.PAIRS if size == constitutive.REDUCED else constitutive.FULL_PAIRS
        for column, (i, j) in enumerate(pairs):
            gradient[:, i, j] = second[:, column] - (i == j)
        elastic = 0.5 * (gradient + np.swapaxes(gradient, 1, 2)) - _inelastic_strain(trial[0])
        elastic = elastic - (rises[1][:, None] * expansion)[:, :, None] * np.eye(3)
        expected = ((lame * np.trace(elastic, axis1=1, axis2=2))[:, None, None] * np.eye(3)
                    + 2.0 * shear[:, None, None] * elastic)
        errors['total stress'] = float(np.abs(cauchy - expected).max() / np.abs(expected).max())
    small = start + 1e-4 * rng.uniform(-1.0, 1.0, start.shape)
    history, stresses = points.initial_history(), []
    for before, after in ((none, none), (none, rises[1]), (rises[1], none)):   # dt = 0: no creep; below yield
        _, _, history, stress = points.evaluate(small, history, points.step(0.0, before, after))
        stresses.append(stress)
    errors['cycle'] = float(np.abs(stresses[2] - stresses[0]).max() / np.abs(stresses[0]).max())
    if float(np.abs(stresses[1] - stresses[0]).max()) < 0.01 * float(np.abs(stresses[0]).max()):
        errors['cycle'] = math.inf   # the hot stress must differ: else no factor acted
    return errors


def _accepted_refusals() -> list:
    """What should have been refused and was not."""
    factor = {'youngs_modulus_factor': _line(_STIFFNESS_SLOPE)}
    rise = np.full(_POINT_COUNT, 200.0)
    zero = np.zeros(_POINT_COUNT)
    from . import constitutive
    branches = constitutive.checked_constants('viscoelastic', {'relaxation_branches': ((1.0, 1e9, 1e9),)}, None)
    checks = {
        'viscoelastic': lambda: _law_points('viscoelastic', branches, factor),
        'mooney_rivlin': lambda: _law_points('mooney_rivlin', {'c10': 1e6, 'c01': 1e6, 'bulk_modulus': 1e9}, factor),
        'poisson_ratio beyond 0.5': lambda: _law_points(
            'linear_elastic', {}, {'poisson_ratio_factor': _line(5e-3)}).step(1.0, zero, rise),
        'stiffness factor <= 0': lambda: _law_points(
            'linear_elastic', {}, {'youngs_modulus_factor': _line(-1.0 / 200.0)}).step(1.0, zero, rise)}
    accepted = []
    for name, check in checks.items():
        try:
            check()
        except ValueError:
            continue
        accepted.append(name)
    return accepted


def _check_points(results_by_name):
    from . import constitutive
    from .definition_material_laws import law_assignment
    rng = np.random.default_rng(2031)
    worst, details = dict.fromkeys(_POINT_TOLERANCES, 0.0), {}
    laws = {**_CONSTANTS, 'anand': _anand_constants()}
    missing = {name for name, law in constitutive.LAWS.items()
               if set(constitutive.ELASTIC_FACTORS) <= set(law.factors)} ^ set(laws)
    for model, constants in laws.items():
        for size in (constitutive.REDUCED, constitutive.FULL):
            errors = _point_errors(model, constants, size, rng)
            details[f'{model} {size}'] = errors
            worst = {name: max(value, errors.get(name, 0.0)) for name, value in worst.items()}
    model, _, factors = law_assignment({'material_model': 'library', 'library_law': 'sac305_anand',
                                        'youngs_modulus_factor': '(61251 - 58.5*T) / 43800'}, {})
    passed = 'youngs_modulus_factor' in factors
    worst['library'] = (abs(float(factors['youngs_modulus_factor'](298.15)) - (61251.0 - 58.5 * 298.15) / 43800.0)
                        if passed and model == 'anand' else math.inf)
    accepted = _accepted_refusals()
    worst['refusals'] = float(len(accepted) + len(missing))
    return scaled_worst_result(worst, {**_POINT_TOLERANCES, 'library': 1e-12, 'refusals': 0.5}, details=details,
                               accepted=accepted, laws_not_covered=sorted(missing))


# ---- nonlinear_solid_stiffness_heating: E(T) = E (1 - 8e-4 (T - T_0)), nu(T) = nu (1 + 4e-4 (T - T_0)), dT(t) = 300 K
# min(t, 2 - t), t = 0 .. 2 s.
# 'held': an axisymmetric linear-elastic bar between two rollers, sides free: sigma = -E(T) alpha dT at every time
# (nothing of the path), 0 again at the end; u_r = (1 + nu(T)) alpha dT r.
# 'loaded_3d': a 3D bar on rollers under the constant end traction p (from the first step on): u_z = (alpha dT + p /
# E(T)) z, so a factor kept from an earlier temperature would show.
# 'plastic': the held bar with J2, H_iso, H_kin and yield(T) = 250 MPa (1 - 5e-4 (T - T_0)): the 1D return with the
# end-of-step constants (backward Euler, the law's own scheme) of stress, plastic strain, work; u_r = (alpha dT - nu(T)
# sigma / E(T) - eps_p / 2) r.
_STEEL = (200e9, 0.3)
_BAR = (1e-3, 2e-3)
_SPOT = (0.5e-3, 1.5e-3)
_HEATING = 300.0
_BAR_ALPHA = 17e-6
_DURATION, _STEP = 2.0, 0.25
_HARDENING = (1e9, 2e9)
_YIELD_STRESS = 250e6
_TRACTION = 100e6
_E_SLOPE, _NU_SLOPE, _YIELD_SLOPE = -8e-4, 4e-4, -5e-4
_HEATING_TOLERANCE = 2e-6                      # Newton at 1e-11, float32 material arrays and samples


def _factor(slope):
    return f'1 + {slope!r}*(T - {_T_0!r})'


def _heating_spec(run):
    settings = {'time_step': _STEP, 'youngs_modulus_factor': _factor(_E_SLOPE),
                'poisson_ratio_factor': _factor(_NU_SLOPE)}
    heating = FeatureSpec('heating', 'temperature_change', ['all'],
                          {'delta_T': _HEATING, 'time_factor': 'min(t, 2 - t)'})
    material = MaterialSpec('steel', properties={'youngs_modulus': _STEEL[0], 'poisson_ratio': _STEEL[1],
                                                 'alpha': _BAR_ALPHA}, selection=['all'])
    if run == 'loaded_3d':
        size, spot = (_CELL, _CELL, _BAR[1]), (0.5 * _CELL, 0.5 * _CELL, _BAR[1])
        features = [FeatureSpec('base', 'roller', ['x_lo', 'y_lo', 'z_lo']), heating,
                    FeatureSpec('pull', 'boundary_load', ['z_hi'], {'t_z': _TRACTION}),
                    _probe('lift', 'u_z'), _average('stress', 'stress_zz')]
        return _spec('nonlinear solid, loaded bar with a stiffness that follows the temperature (3D)', size, settings,
                     features, [material], _DURATION, [_point('p', spot)])
    settings['geometry'] = 'axisymmetric'
    features = [FeatureSpec('ends', 'roller', ['y_lo', 'y_hi']), heating, _probe('stress', 'stress_yy'),
                _probe('radial', 'u_x')]
    if run == 'plastic':
        settings.update(material_model='j2_plasticity', yield_stress=_YIELD_STRESS,
                        isotropic_hardening=_HARDENING[0], kinematic_hardening=_HARDENING[1],
                        yield_stress_factor=_factor(_YIELD_SLOPE))
        features += [_probe('plastic', 'equivalent_inelastic_strain'), _average('work', 'inelastic_work_density')]
    return _spec(f'nonlinear solid, held bar with a stiffness that follows the temperature ({run})', _BAR, settings,
                 features, [material], _DURATION, [_point('p', _SPOT)])


def _heating_specs():
    return {run: _heating_spec(run) for run in ('held', 'loaded_3d', 'plastic')}


def _plastic_bar(strains, moduli, yields) -> np.ndarray:
    """Rows (stress, plastic strain, accumulated plastic strain, work density) of the uniaxial return at mechanical
    strains with a stiffness and a yield stress per sample."""
    isotropic, kinematic = _HARDENING
    plastic = accumulated = work = 0.0
    rows = []
    for strain, youngs, yield_stress in zip(strains, moduli, yields):
        relative = youngs * (strain - plastic) - kinematic * plastic
        step = max(abs(relative) - (yield_stress + isotropic * accumulated), 0.0) / (youngs + isotropic + kinematic)
        sign = math.copysign(1.0, relative)
        work += ((yield_stress + isotropic * (accumulated + 0.5 * step)) * step
                 + kinematic * (plastic * sign * step + 0.5 * step * step))
        plastic += sign * step
        accumulated += step
        rows.append((youngs * (strain - plastic), plastic, accumulated, work))
    return np.array(rows)


def _check_heating(results_by_name):
    errors, details = {}, {}
    alpha = float32_value(_BAR_ALPHA)
    for run, results in results_by_name.items():
        times, stress = _series(results, 'stress')
        if times.size != int(round(_DURATION / _STEP)):
            errors[f'{run} samples'] = math.inf
            continue
        rise = _HEATING * np.minimum(times, _DURATION - times)
        youngs = float32_value(_STEEL[0]) * (1.0 + _E_SLOPE * rise)
        poisson = float32_value(_STEEL[1]) * (1.0 + _NU_SLOPE * rise)
        if run == 'loaded_3d':
            pairs = {'stress': (stress, np.full(times.size, _TRACTION)),
                     'u_z': (_series(results, 'lift')[1], (alpha * rise + _TRACTION / youngs) * _BAR[1])}
        else:
            expected = np.zeros((times.size, 4))
            expected[:, 0] = -youngs * alpha * rise
            if run == 'plastic':
                expected = _plastic_bar(-alpha * rise, youngs, _YIELD_STRESS * (1.0 + _YIELD_SLOPE * rise))
            radial = (alpha * rise - poisson * expected[:, 0] / youngs - 0.5 * expected[:, 1]) * _SPOT[0]
            pairs = {'stress': (stress, expected[:, 0]), 'u_r': (_series(results, 'radial')[1], radial)}
            if run == 'plastic':
                pairs['plastic strain'] = (_series(results, 'plastic')[1], expected[:, 2])
                pairs['work density'] = (_series(results, 'work')[1], expected[:, 3])
        for name, (value, reference) in pairs.items():
            errors[f'{run} {name}'] = float(np.abs(value - reference).max() / np.abs(reference).max())
        details[run] = {'times': times.tolist(), 'measured_stress': stress.tolist(),
                        'expected_stress': pairs['stress'][1].tolist()}
    return scaled_worst_result(errors, dict.fromkeys(errors, _HEATING_TOLERANCE), **details)


NONLINEAR_MATERIAL_CASES = (
    SelfTestCase(
        name='nonlinear_solid_stiffness_points',
        label='Nonlinear solid: stiffness of the temperature at single points (every law, tangents, closed cycles)',
        description=('No model run. Every law that takes a stiffness factor of T, in the 2D and the 3D layout, with '
                     'thermal strain and all its constants moving with the temperature: tangents against central '
                     'differences (Chaboche: their symmetric part), stress = present moduli x elastic strain after '
                     'plastic or creep flow, the starting stress back after a closed temperature cycle, the factor of '
                     'a published law, and the refusals (viscoelastic, Mooney-Rivlin, factors out of range). '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=no_runs, check=_check_points),
    SelfTestCase(
        name='nonlinear_solid_stiffness_heating',
        label='Nonlinear solid: bars heated and cooled with a stiffness of the temperature (elastic, plastic, 3D)',
        description=('E and nu follow the temperature through 0 -> 300 K -> 0: a held elastic bar (stress -E(T) alpha '
                     'dT, none left at the end), a 3D bar under a constant end load (displacement alpha dT + p / E(T)) '
                     'and a held J2 bar with a yield stress of T against the uniaxial return map, within '
                     f'{_HEATING_TOLERANCE:g} of their largest value. measured = error in tolerance units, tolerance '
                     '1.'),
        specs=_heating_specs, check=_check_heating),
)
