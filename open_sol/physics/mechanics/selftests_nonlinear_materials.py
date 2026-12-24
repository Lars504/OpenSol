"""Self-tests of the elasticity of the nonlinear solids (definition_nonlinear_solid registers them): elastic constants
that follow the temperature, at single points of every law that takes them (tangents, stress from the elastic strain
and the present moduli, closed temperature cycles, refusals) and in heated bars of a few P1 elements against closed
forms and a scalar plastic integration written here; anisotropic (c_ij) linear elastic domains, per element, in held
blocks and layered stacks against closed forms and beside the linear solid types."""
import copy
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import (cpu_defaults, float32_value, last_value, lithium_niobate_entry, no_runs,
                                       scaled_worst_result)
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


# ---- nonlinear_solid_stiffness_points: MaterialPoints of one law at 6 points in both layouts of F, thermal strain, E,
# nu and (where the law has them) the other constants falling with T.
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


# ---- nonlinear_solid_anisotropic_points: elements and points alone. Elements: void, isotropic E / nu, the c_ij of the
# same solid, silicon turned by 45 degrees about the film normal (<110> in plane), a random positive definite C.
# 'isotropic twin': the c_ij of an isotropic solid give the stress, the tangent and the modulus of its E and nu.
# 'modulus': silicon <110>: 1 / E = s11 - (s11 - s12 - s44 / 2) / 2 (cubic, Nye), the largest along the model axes.
# 'stress': C(T) : (eps - alpha dT) in both layouts through MaterialPoints against the contraction written out in tensor
# indices here; 'tangent': the same tensor. refusals: a plastic law on c_ij, a poisson_ratio_factor on them, c_ij that
# are not positive definite (validated level), an axisymmetric c16; validation: the crystal of the stack below under
# j2_plasticity is an error on it, the stack itself has none.
_SILICON = {'c11': 1.6564e11, 'c12': 0.6394e11, 'c44': 0.7951e11}   # as crystal_tensors 'silicon'
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_ANISOTROPIC_POINT_TOLERANCES = {'isotropic twin': 1e-6, 'modulus': 1e-6, 'stress': 1e-12, 'tangent': 1e-12,
                                 'refusals': 0.5, 'validation': 0.5}


def _turned_silicon() -> dict:
    """c_ij [Pa] of silicon with x, y along <110> and z along [001]."""
    c11, c12, c44 = _SILICON['c11'], _SILICON['c12'], _SILICON['c44']
    mean = 0.5 * (c11 + c12)
    return {'c11': mean + c44, 'c22': mean + c44, 'c12': mean - c44, 'c33': c11, 'c13': c12, 'c23': c12, 'c44': c44,
            'c55': c44, 'c66': 0.5 * (c11 - c12)}


def _full_matrix(entries) -> np.ndarray:
    matrix = np.zeros((6, 6))
    for name, value in entries.items():
        row, column = int(name[1]) - 1, int(name[2]) - 1
        matrix[row, column] = matrix[column, row] = value
    return matrix


def _element_materials(matrices, names):
    """A stand-in for MaterialGrid: element 0 void, 1 isotropic, 2 .. the c_ij of matrices (n, 6, 6)."""
    count = 2 + len(matrices)
    youngs, poisson = np.zeros(count), np.zeros(count)
    youngs[1], poisson[1] = _ELASTIC
    arrays = {'youngs_modulus': youngs, 'poisson_ratio': poisson}
    for name in names:
        arrays[name] = np.concatenate(([np.nan, np.nan], [matrix[int(name[1]) - 1, int(name[2]) - 1]
                                                          for matrix in matrices]))
    return SimpleNamespace(property_names=lambda: tuple(arrays), **arrays)


def _tensor_of(matrix) -> np.ndarray:
    """(3, 3, 3, 3) C_ijkl of a Voigt matrix."""
    tensor = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            for first in {(i, j), (j, i)}:
                for second in {(k, l), (l, k)}:
                    tensor[first + second] = matrix[a, b]
    return tensor


def _anisotropic_points(errors, size, elasticity, tensors, rng):
    """Stress and tangent of two points per element (void left out) in one F layout, C following the temperature."""
    from . import constitutive
    from .material_points import MaterialGroup, MaterialPoints
    elements = np.repeat(np.arange(1, elasticity.solid.size), 2)
    crystal = elasticity.tensor_points(elements)
    factors = {'youngs_modulus_factor': _line(_STIFFNESS_SLOPE)}
    groups = []
    for anisotropic in (False, True):
        rows = np.flatnonzero(crystal == anisotropic)
        local = elements[rows]
        groups.append(MaterialGroup('linear_elastic', rows, local, elasticity.youngs[local], elasticity.poisson[local],
                                    {}, factors, 'points',
                                    elasticity.point_stiffness(local) if anisotropic else None))
    points = MaterialPoints(groups, elements.size, _T_0)
    rise = np.linspace(20.0, 160.0, elasticity.solid.size)
    expansion = np.tile(_ALPHA, (elasticity.solid.size, 1))
    pairs = constitutive.PAIRS if size == constitutive.REDUCED else constitutive.FULL_PAIRS
    deformation = constitutive.identity(size, elements.size)
    deformation += np.repeat(1e-3 * rng.uniform(-1.0, 1.0, (elasticity.solid.size - 1, size)), 2, axis=0)
    first, moduli, _, cauchy = points.evaluate(deformation, points.initial_history(),
                                               points.step(1.0, 0.0 * rise, rise, expansion))
    for point, element in enumerate(elements):
        tensor = tensors[element] * (1.0 + _STIFFNESS_SLOPE * rise[element])
        strain = np.zeros((3, 3))
        for (i, j), value in zip(pairs, deformation[point]):
            strain[i, j] = value - (i == j)
        strain = 0.5 * (strain + strain.T) - rise[element] * np.diag(_ALPHA)
        expected = np.einsum('ijkl,kl->ij', tensor, strain)
        if size == constitutive.REDUCED:   # the drawing's stresses: T_yz, T_xz of a crystal are not carried
            expected[2, :2] = expected[:2, 2] = 0.0
        scale = np.abs(expected).max()
        rows = np.array([[tensor[i, j, k, l] for k, l in pairs] for i, j in pairs])
        errors['stress'] = max(errors['stress'], np.abs(cauchy[point] - expected).max() / scale,
                               np.abs(first[point] - [expected[pair] for pair in pairs]).max() / scale)
        errors['tangent'] = max(errors['tangent'], np.abs(moduli[point] - rows).max() / np.abs(rows).max())
    # element 2 is element 1 written as c_ij: same strain, same temperature
    errors['isotropic twin'] = max(errors['isotropic twin'], *(
        np.abs(tensors[2] - tensors[1]).max() / np.abs(tensors[1]).max(),
        abs(elasticity.modulus[2] / elasticity.modulus[1] - 1.0)))


def _raises(call) -> bool:
    try:
        call()
    except ValueError:
        return True
    return False


def _check_anisotropic_points(results_by_name):
    from ...model.validate import validate
    from .anisotropic_elasticity import plane_elasticity, solid_elasticity_3d
    from .materials import STIFFNESS_TENSOR_ARRAYS, STIFFNESS_TENSOR_ARRAYS_3D
    from .material_points import MaterialGroup
    from ...core.model_check import STRICT
    rng = np.random.default_rng(2032)
    youngs, poisson = _ELASTIC
    shear, lame = youngs / (2.0 * (1.0 + poisson)), youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    isotropic = np.diag([2.0 * shear] * 3 + [shear] * 3)
    isotropic[:3, :3] += lame
    silicon = _full_matrix(_turned_silicon())
    factor = rng.uniform(-1.0, 1.0, (6, 6))
    matrices = [isotropic, silicon, 1e11 * (factor @ factor.T + 0.5 * np.eye(6))]
    tensors = [None] + [_tensor_of(matrix) for matrix in (isotropic, *matrices)]
    window = np.ones(5, dtype=bool)
    errors = dict.fromkeys(_ANISOTROPIC_POINT_TOLERANCES, 0.0)

    def label():
        return 'elements'
    compliance = {name: np.linalg.inv(_full_matrix({
        'c11': _SILICON['c11'], 'c22': _SILICON['c11'], 'c33': _SILICON['c11'], 'c12': _SILICON['c12'],
        'c13': _SILICON['c12'], 'c23': _SILICON['c12'], 'c44': _SILICON['c44'], 'c55': _SILICON['c44'],
        'c66': _SILICON['c44']}))[index] for name, index in (('s11', (0, 0)), ('s12', (0, 1)), ('s44', (3, 3)))}
    modulus_110 = 1.0 / (compliance['s11'] - 0.5 * (compliance['s11'] - compliance['s12'] - 0.5 * compliance['s44']))
    plane = _element_materials(matrices, STIFFNESS_TENSOR_ARRAYS)
    full = _element_materials(matrices, STIFFNESS_TENSOR_ARRAYS_3D)
    for size, (elasticity, coefficients) in ((5, plane_elasticity(plane, window, False, label, STRICT)),
                                             (9, solid_elasticity_3d(full, window, label, STRICT))):
        if elasticity.solid.tolist() != [False] + [True] * 4 or elasticity.tensor.tolist() != [False] * 2 + [True] * 3:
            errors['stress'] = math.inf
            continue
        errors['modulus'] = max(errors['modulus'], abs(elasticity.modulus[3] / modulus_110 - 1.0))
        _anisotropic_points(errors, size, elasticity, tensors, rng)
        system = coefficients['c11'] if size == 5 else coefficients[:, 0, 0]
        errors['isotropic twin'] = max(errors['isotropic twin'], abs(system[1] / system[2] - 1.0))
    elements = np.array([3])
    stiffness = elasticity.point_stiffness(elements)
    softening = _full_matrix({**_turned_silicon(), 'c12': 3e11})
    refused = {
        'plastic law': lambda: MaterialGroup('j2_plasticity', None, elements, None, None,
                                             _CONSTANTS['j2_plasticity'], {}, 'points', stiffness),
        'poisson_ratio_factor': lambda: MaterialGroup('linear_elastic', None, elements, None, None, {}, {
            'poisson_ratio_factor': _line(0.0)}, 'points', stiffness),
        'indefinite 2D': lambda: plane_elasticity(_element_materials([softening], STIFFNESS_TENSOR_ARRAYS),
                                                  np.ones(3, dtype=bool), False, label, STRICT),
        'indefinite 3D': lambda: solid_elasticity_3d(_element_materials([softening], STIFFNESS_TENSOR_ARRAYS_3D),
                                                     np.ones(3, dtype=bool), label, STRICT),
        'axisymmetric shear coupling': lambda: plane_elasticity(plane, window, True, label, STRICT)}
    accepted = [name for name, call in refused.items() if not _raises(call)]
    errors['refusals'] = float(len(accepted))
    sound = _stack_spec('stack')
    wrong = _stack_spec('stack')
    wrong.physics[0].features = [feature for feature in wrong.physics[0].features if feature.type != 'material_model']
    messages = [[issue.message for issue in validate(spec) if issue.level == 'error'] for spec in (sound, wrong)]
    errors['validation'] = float(bool(messages[0]) or len(messages[1]) != 1 or 'j2_plasticity' not in messages[1][0])
    return scaled_worst_result({name: float(value) for name, value in errors.items()}, _ANISOTROPIC_POINT_TOLERANCES,
                               accepted=accepted, messages=messages)


# ---- nonlinear_solid_anisotropic_blocks: linear_elastic on c_ij in models.
# 'held': a 3D silicon block with <110> along x and y, rollers on its sides and foot, end traction p, dT, C(T) = f C:
# p / f = -c13 (alpha_x + alpha_y) dT + c33 (eps - alpha_z dT) gives eps = eps_zz, then sigma_xx.
# 'stack', 'stack_axisymmetric': the same crystal (sagittal: x <110>, y [001]) on a plastic layer (J2, isotropic
# hardening), sides held, load -p on top, cooled: each layer in uniaxial strain. Crystal as above; plastic: q = sigma_yy
# - sigma_xx = 2 G (eps - 3/2 eps_p) = -(sigma_y - H eps_p), sigma_yy = K (eps - 3 alpha dT) + 2/3 q = -p.
# 'twin_2d', 'twin_3d': turned lithium niobate (every 2D resp. 21 entries set), clamped foot, traction with shear on
# top, dT, beside the linear solid type on the same mesh: nodal displacements of the two equal.
_CRYSTAL_ALPHA = {'alpha_xx': 2.6e-6, 'alpha_yy': 4.0e-6, 'alpha_zz': 6.0e-6}
_CRYSTAL_RISE = 120.0
_PRESS = 400e6
_COOLING = -40.0
_LAYER = 1e-3                                  # thickness of each layer [m]
_TWIN_EULER = [30.0, 50.0, 70.0]
_TWIN_POINT = {2: (1e-3, 1e-3), 3: (1e-3, 0.5e-3, 1e-3)}
_BLOCK_TOLERANCE = 2e-6                        # float32 material arrays and samples; direct factors


def _held_spec():
    size = (_CELL, _CELL, 2.0 * _CELL)
    material = MaterialSpec('die', properties={**_turned_silicon(), **_CRYSTAL_ALPHA}, selection=['all'])
    features = [FeatureSpec('sides', 'roller', ['x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo']),
                FeatureSpec('press', 'boundary_load', ['z_hi'], {'t_z': -_PRESS}),
                FeatureSpec('heating', 'temperature_change', ['all'], {'delta_T': _CRYSTAL_RISE}),
                _probe('lift', 'u_z'), _average('mean_xx', 'stress_xx'), _average('mean_yy', 'stress_yy'),
                _average('mean_zz', 'stress_zz')]
    spec = _spec('nonlinear solid, held silicon block (3D)', size, {'youngs_modulus_factor': _factor(_E_SLOPE)},
                 features, [material], 1.0, [_point('p', (0.5 * _CELL, 0.5 * _CELL, size[2]))])
    spec.study = StudySpec(type=STATIONARY_STUDY)
    return spec


def _stack_spec(run):
    crystal = {'model': 'crystal', 'crystal': 'silicon', 'euler_deg': [45.0, 0.0, 0.0], 'plane': 'sagittal'}
    materials = [MaterialSpec('steel', properties={'youngs_modulus': _STEEL[0], 'poisson_ratio': _STEEL[1],
                                                   'alpha': _BAR_ALPHA}, selection=['foot']),
                 MaterialSpec('silicon_die', properties={'alpha': _CRYSTAL_ALPHA['alpha_xx']}, dispersion=[crystal],
                              selection=['die'])]
    width, top = 2.0 * _CELL, 2.0 * _LAYER
    geometry = [GeometrySpec('foot', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': width, 'y1': _LAYER}),
                GeometrySpec('die', 'rectangle', {'x0': 0.0, 'y0': _LAYER, 'x1': width, 'y1': top}),
                _point('middle', (_CELL, _LAYER)), _point('top', (_CELL, top))]
    features = [FeatureSpec('sides', 'roller', ['x_lo', 'x_hi', 'y_lo']),
                FeatureSpec('press', 'boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': -_PRESS}),
                FeatureSpec('cooling', 'temperature_change', ['all'], {'delta_T': _COOLING}),
                FeatureSpec('crystal', 'material_model', ['die'], {'material_model': 'linear_elastic'}),
                _probe('middle_y', 'u_y', 'middle'), _probe('top_y', 'u_y', 'top')]
    for layer in ('foot', 'die'):
        features += [_average(f'{layer}_{name}', f'stress_{name}', layer) for name in ('xx', 'yy', 'zz')]
    features.append(_average('strain', 'equivalent_plastic_strain', 'foot'))
    settings = {'material_model': 'j2_plasticity', 'yield_stress': _YIELD_STRESS, 'isotropic_hardening': _HARDENING[0],
                'geometry': 'axisymmetric' if run == 'stack_axisymmetric' else 'planar', 'load_steps': 4}
    spec = _spec(f'nonlinear solid, crystal on a plastic layer ({run})', (width, top), settings, features, materials,
                 1.0, geometry)
    spec.study = StudySpec(type=STATIONARY_STUDY)
    return spec


def _twin_spec(dimensions):
    three_d = dimensions == 3
    size = (1e-3, 0.5e-3, 1e-3) if three_d else (1e-3, 1e-3)
    material = MaterialSpec('crystal', properties=dict(_CRYSTAL_ALPHA), selection=['all'], dispersion=[
        lithium_niobate_entry(_TWIN_EULER, 'full' if three_d else 'sagittal')])
    axes = 'xyz'[:dimensions]
    traction = dict(zip(('t_x', 't_y', 't_z'), (30e6, -20e6, 50e6)))
    features = [FeatureSpec('clamp', 'fixed', [f'{axes[-1]}_lo']),
                FeatureSpec('press', 'boundary_load', [f'{axes[-1]}_hi'], {f't_{axis}': traction[f't_{axis}']
                                                                           for axis in axes}),
                FeatureSpec('heating', 'temperature_change', ['all'], {'delta_T': _CRYSTAL_RISE}),
                *(_probe(f'move_{axis}', f'u_{axis}') for axis in axes)]
    spec = _spec(f'nonlinear solid, crystal block beside the linear solid ({dimensions}D)', size,
                 {'discretization': 'quadratic'}, features, [material], 1.0, [_point('p', _TWIN_POINT[dimensions])])
    linear = 'solid_mechanics_3d' if three_d else 'solid_mechanics'
    spec.physics.append(PhysicsSpec('linear', linear, settings={'discretization': 'quadratic'},
                                    features=copy.deepcopy(features)))
    spec.study = StudySpec(type=STATIONARY_STUDY)
    return spec


def _block_specs():
    return {'held': _held_spec(), 'stack': _stack_spec('stack'), 'stack_axisymmetric': _stack_spec(
        'stack_axisymmetric'), 'twin_2d': _twin_spec(2), 'twin_3d': _twin_spec(3)}


def _crystal_layer(load, rise, alpha, factor=1.0) -> tuple:
    """(axial strain along [001], sigma along x, sigma along y) of the turned silicon with both <110> directions held
    and the axial stress `load`."""
    c = {name: float32_value(value) for name, value in _turned_silicon().items()}
    alpha_x, alpha_y, alpha_z = (float32_value(value) * rise for value in alpha)
    axial = (load / factor + c['c13'] * (alpha_x + alpha_y)) / c['c33'] + alpha_z
    lateral = [factor * (-c['c11'] * own - c['c12'] * other + c['c13'] * (axial - alpha_z))
               for own, other in ((alpha_x, alpha_y), (alpha_y, alpha_x))]
    return (axial, *lateral)


def _check_blocks(results_by_name):
    errors, expected_values = {}, {}
    factor = 1.0 + _E_SLOPE * _CRYSTAL_RISE
    axial, stress_x, stress_y = _crystal_layer(-_PRESS, _CRYSTAL_RISE, tuple(_CRYSTAL_ALPHA.values()), factor)
    expected = {'held': {'lift': axial * 2.0 * _CELL, 'mean_xx': stress_x, 'mean_yy': stress_y,
                         'mean_zz': -_PRESS}}
    die_alpha = (_CRYSTAL_ALPHA['alpha_xx'],) * 3
    die, die_x, _ = _crystal_layer(-_PRESS, _COOLING, die_alpha)
    youngs, poisson = (float32_value(value) for value in _STEEL)
    bulk, shear = youngs / (3.0 * (1.0 - 2.0 * poisson)), youngs / (2.0 * (1.0 + poisson))
    thermal = 3.0 * bulk * float32_value(_BAR_ALPHA) * _COOLING
    # q = -sigma_y + H eps_p, eps = q / 2 G + 3/2 eps_p, K eps + 2/3 q = thermal - p: linear in eps_p (< 0)
    share = bulk / (2.0 * shear) + 2.0 / 3.0
    plastic = (thermal - _PRESS + share * _YIELD_STRESS) / (share * _HARDENING[0] + 1.5 * bulk)
    deviator = -_YIELD_STRESS + _HARDENING[0] * plastic
    foot = deviator / (2.0 * shear) + 1.5 * plastic
    for run in ('stack', 'stack_axisymmetric'):
        expected[run] = {'middle_y': foot * _LAYER, 'top_y': (foot + die) * _LAYER, 'die_xx': die_x, 'die_zz': die_x,
                         'die_yy': -_PRESS, 'foot_yy': -_PRESS, 'foot_xx': -_PRESS - deviator,
                         'foot_zz': -_PRESS - deviator, 'strain': abs(plastic)}
    for run, values in expected.items():
        for name, value in values.items():
            measured = last_value(results_by_name[run], _PHYSICS, name)
            scale = abs(value) if name in ('lift', 'middle_y', 'top_y', 'strain') else _PRESS
            errors[f'{run} {name}'] = abs(measured - value) / scale
    for run, axes in (('twin_2d', 'xy'), ('twin_3d', 'xyz')):
        pairs = [[last_value(results_by_name[run], physics, f'move_{axis}') for axis in axes]
                 for physics in (_PHYSICS, 'linear')]
        expected_values[run] = pairs
        errors[f'{run} displacement'] = float(np.abs(np.subtract(*pairs)).max() / np.abs(pairs[1]).max())
    return scaled_worst_result(errors, dict.fromkeys(errors, _BLOCK_TOLERANCE), expected=expected,
                               twins=expected_values)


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
    SelfTestCase(
        name='nonlinear_solid_anisotropic_points',
        label='Nonlinear solid: anisotropic linear elasticity of elements and points (2D and 3D layout)',
        description=('No model run. c_ij elements beside isotropic and void ones: solid mask, stress and tangent C(T) '
                     ': (strain - alpha dT) against the tensor contraction, the c_ij of an isotropic solid against its '
                     'E and nu, the modulus of silicon <110> that scales penalties, and the refusals (plastic law or '
                     'Poisson factor on c_ij, a stiffness that is not positive definite, shear coupling in an '
                     'axisymmetric solid, the validation error). measured = error in tolerance units, tolerance 1.'),
        specs=no_runs, check=_check_anisotropic_points),
    SelfTestCase(
        name='nonlinear_solid_anisotropic_blocks',
        label='Nonlinear solid: crystal blocks and a crystal on a plastic layer',
        description=('A held silicon block (3D, stiffness of the temperature, heated and pressed) and a silicon die on '
                     'a yielding steel layer (plane strain and axisymmetric, cooled and pressed) against closed forms; '
                     'a lithium niobate block turned to a general C beside solid_mechanics / solid_mechanics_3d on the '
                     f'same mesh. Within {_BLOCK_TOLERANCE:g}; measured = error in tolerance units, tolerance 1.'),
        specs=_block_specs, check=_check_blocks),
)
