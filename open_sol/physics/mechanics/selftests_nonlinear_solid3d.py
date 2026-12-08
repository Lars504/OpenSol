"""Self-tests of the nonlinear_solid_3d type (definition_nonlinear_solid3d registers them), each against a closed form:
J2 plasticity through a tension / reverse-compression cycle and a quadratic stationary tension (uniaxial return map),
neo-Hookean and Mooney-Rivlin uniaxial stretch (principal-stretch formulas), the full-F material layer alone (simple
shear, the 9-row layout against the 2D reduced one, the consistent tangents against central differences), Norton creep
under constant stress, a step-loaded bar (1D wave) with Newmark and generalised-alpha, a block pressed on a rigid plane
(uniform contact pressure; P1 penalty, P2 augmented Lagrangian) and Hertz contact of a sphere (heavy, gmsh)."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, no_runs, scaled_worst_result, skip_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_nonlinear_solid import (_creep_rate, _lateral_stretch, _mooney_nominal, _neo_hookean_nominal,
                                        uniaxial_j2)

_PHYSICS = 'structure'
_TYPE = 'nonlinear_solid_3d'   # = definition_nonlinear_solid3d.NONLINEAR_SOLID_3D_TYPE_NAME (no definition import)
_POINT = 'p'
_STEEL = (200e9, 0.3)


def _spec(title, size, settings, features, properties, cell, study, geometry=(), selection=('all',), mesh=None):
    """One nonlinear_solid_3d model on builtin uniform tetrahedra (or `mesh`), cpu backend."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]),
        geometry=list(geometry),
        materials=[MaterialSpec('solid', properties=dict(properties), selection=list(selection))],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings=dict(settings), features=list(features))],
        meshes=[mesh or MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study)


def _probes(components):
    return [FeatureSpec(f'{name}_p', 'solid_probe', [_POINT], {'component': name}) for name in components]


def _series(results, name) -> tuple:
    series = results.result(_PHYSICS, f'{name}_p')
    return np.asarray(series['t'], dtype=np.float64), np.asarray(series['values'], dtype=np.float64)


# ---- bar 1 x 1 x 2 mm: rollers on x_lo, y_lo, z_lo (no rigid motion, lateral faces free), pulled on z_hi; the
# homogeneous uniaxial states of these cases lie in the P1 space (u linear in x, y, z), so P1 is exact
_BAR = (1e-3, 1e-3, 2e-3)
_BAR_CELL = 0.5e-3
_BAR_POINT = (0.6e-3, 0.6e-3, 1.5e-3)
_BAR_AREA = _BAR[0] * _BAR[1]
_BAR_SETTINGS = {'discretization': 'linear', 'tolerance': 1e-11, 'max_iterations': 30}
_ROLLERS = [FeatureSpec('symmetry', 'roller', ['x_lo', 'y_lo', 'z_lo'])]


def _bar_spec(title, settings, features, study, properties=None):
    youngs, poisson = _STEEL
    return _spec(title, _BAR, {**_BAR_SETTINGS, **settings}, _ROLLERS + features,
                 properties or {'youngs_modulus': youngs, 'poisson_ratio': poisson}, _BAR_CELL, study,
                 geometry=[GeometrySpec(_POINT, 'point', dict(zip(('x', 'y', 'z'), _BAR_POINT)))])


def _pull(value, axis='z'):
    return FeatureSpec('pull', 'displacement', [f'{axis}_hi'],
                       {name: (value if name == f'u_{axis}' else None) for name in ('u_x', 'u_y', 'u_z')})


# ---- nonlinear_solid_3d_j2_cycle: J2 (yield 250 MPa, H_iso 1 GPa, H_kin 2 GPa). 'cycle' (P1, time_dependent
# quasi_static, dt 0.25 s): axial strain eps(t) = eps_max min(t, 2 - t) to 0.5 % and back to -0.5 % (t = 3 s); 'tension'
# (P2, stationary, 4 load steps) pulled along x to eps_max. The 1D backward-Euler return of the same strain samples is
# exact for linear hardening: sigma_zz, alpha and u_x = (-nu sigma / E - eps_p / 2) x at the probe; the tension's
# reaction F_x = sigma L_y L_z.
_J2_SETTINGS = {'material_model': 'j2_plasticity', 'yield_stress': 250e6, 'isotropic_hardening': 1e9,
                'kinematic_hardening': 2e9}
_J2_STRAIN = 5e-3
_J2_STEP = 0.25
_J2_DURATION = 3.0
_J2_TOLERANCE = 1e-6


def _j2_specs():
    cycle = _bar_spec('3D J2 plasticity, bar, tension-compression cycle', {**_J2_SETTINGS, 'time_step': _J2_STEP},
                      [_pull(f'{_J2_STRAIN * _BAR[2]!r}*min(t, 2 - t)'),
                       *_probes(('stress_zz', 'equivalent_plastic_strain', 'u_x'))],
                      StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _J2_DURATION}))
    tension = _bar_spec('3D J2 plasticity, quadratic bar, stationary tension along x',
                        {**_J2_SETTINGS, 'discretization': 'quadratic', 'load_steps': 4},
                        [_pull(_J2_STRAIN * _BAR[0], 'x'), *_probes(('stress_xx', 'equivalent_plastic_strain'))],
                        StudySpec(type=STATIONARY_STUDY))
    return {'cycle': cycle, 'tension': tension}


def _check_j2(results_by_name):
    youngs, poisson = (float32_value(value) for value in _STEEL)
    hardening = (_J2_SETTINGS['yield_stress'], _J2_SETTINGS['isotropic_hardening'], _J2_SETTINGS['kinematic_hardening'])
    errors, tolerances, details = {}, {}, {}
    times, stress = _series(results_by_name['cycle'], 'stress_zz')
    expected = uniaxial_j2(_J2_STRAIN * np.minimum(times, 2.0 - times), youngs, *hardening)
    _, equivalent = _series(results_by_name['cycle'], 'equivalent_plastic_strain')
    _, lateral = _series(results_by_name['cycle'], 'u_x')
    expected_lateral = (-poisson * expected[:, 0] / youngs - 0.5 * expected[:, 1]) * _BAR_POINT[0]
    if times.size != int(round(_J2_DURATION / _J2_STEP)):
        errors['cycle samples'], tolerances['cycle samples'] = math.inf, 1.0
    else:
        errors['cycle stress'] = float(np.abs(stress - expected[:, 0]).max()) / hardening[0]
        errors['cycle eps_p'] = float(np.abs(equivalent - expected[:, 2]).max()) / _J2_STRAIN
        errors['cycle u_x'] = float(np.abs(lateral - expected_lateral).max()) / (_J2_STRAIN * _BAR_POINT[0])
        tolerances.update({'cycle stress': _J2_TOLERANCE, 'cycle eps_p': _J2_TOLERANCE, 'cycle u_x': _J2_TOLERANCE})
    final = uniaxial_j2([_J2_STRAIN], youngs, *hardening)[-1]
    tension = results_by_name['tension']
    force = float(tension.result(_PHYSICS, 'pull')['F_x'])
    expected_force = final[0] * _BAR[1] * _BAR[2]
    errors['tension reaction'] = abs(force / expected_force - 1.0)
    errors['tension stress'] = abs(_series(tension, 'stress_xx')[1][-1] / final[0] - 1.0)
    errors['tension eps_p'] = abs(_series(tension, 'equivalent_plastic_strain')[1][-1] - final[2]) / _J2_STRAIN
    tolerances.update({'tension reaction': _J2_TOLERANCE, 'tension stress': _J2_TOLERANCE,
                       'tension eps_p': _J2_TOLERANCE})
    details.update(times=times.tolist(), measured_stress=stress.tolist(), expected_stress=expected[:, 0].tolist(),
                   force=force, expected_force=expected_force)
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_3d_hyperelastic_stretch: stationary uniaxial stretch 1.3 of the P1 bar along z (4 load steps),
# compressible neo-Hookean (E 10 MPa, nu 0.45) and Mooney-Rivlin (c10 0.4, c01 0.1, kappa 20 MPa). The lateral stretch
# l_t solves P_x(l_t) = 0 (bisection); checks the nominal axial force P_z L_x L_y and u_x, u_z at the probe.
_STRETCH = 1.3
_RUBBER = (10e6, 0.45)
_MOONEY = {'c10': 0.4e6, 'c01': 0.1e6, 'kappa': 20e6}
_HYPER_TOLERANCE = 1e-6


def _hyper_specs():
    youngs, poisson = _RUBBER
    return {model: _bar_spec(f'3D {model} uniaxial stretch, bar', {'material_model': model, 'load_steps': 4, **extra},
                             [_pull((_STRETCH - 1.0) * _BAR[2]), *_probes(('u_x', 'u_z'))],
                             StudySpec(type=STATIONARY_STUDY),
                             properties={'youngs_modulus': youngs, 'poisson_ratio': poisson})
            for model, extra in (('neo_hookean', {}), ('mooney_rivlin', _MOONEY))}


def _check_hyper(results_by_name):
    youngs, poisson = (float32_value(value) for value in _RUBBER)
    laws = {'neo_hookean': lambda stretches: _neo_hookean_nominal(stretches, youngs, poisson),
            'mooney_rivlin': lambda stretches: _mooney_nominal(stretches, _MOONEY['c10'], _MOONEY['c01'],
                                                               _MOONEY['kappa'])}
    errors, tolerances, details = {}, {}, {}
    for model, law in laws.items():
        lateral = _lateral_stretch(lambda value: law([value, value, _STRETCH])[0])
        axial = law([lateral, lateral, _STRETCH])[2]
        results = results_by_name[model]
        force = float(results.result(_PHYSICS, 'pull')['F_z'])
        expected_force = axial * _BAR_AREA
        u_x = _series(results, 'u_x')[1][-1]
        u_z = _series(results, 'u_z')[1][-1]
        errors[f'{model} force'] = abs(force / expected_force - 1.0)
        errors[f'{model} u_x'] = abs(u_x - (lateral - 1.0) * _BAR_POINT[0]) / ((_STRETCH - 1.0) * _BAR_POINT[0])
        errors[f'{model} u_z'] = abs(u_z - (_STRETCH - 1.0) * _BAR_POINT[2]) / ((_STRETCH - 1.0) * _BAR_POINT[2])
        for item in ('force', 'u_x', 'u_z'):
            tolerances[f'{model} {item}'] = _HYPER_TOLERANCE
        details[model] = {'lateral_stretch': lateral, 'force': force, 'expected_force': expected_force}
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_3d_material_layer (no model run): constitutive.evaluate on full F rows. (1) Simple shear F = I +
# gamma e_x (x) e_y of the neo-Hookean solid (J = 1): sigma = mu (b - I), sigma_xx = mu gamma^2, sigma_xy = mu gamma,
# the rest 0. (2) Every model on planar F (no xz / yz parts): the 9-row P and A at the five reduced pairs equal the 2D
# layout's, the out-of-plane shear rows of P vanish. (3) Every model on a general F: A against central differences of P
# (h 1e-6 on F; the J2 / creep points yield and creep: the consistent tangents of the returns).
_LAYER_TOLERANCES = {'shear': 1e-12, 'layout': 1e-10, 'tangent': 1e-6}
_LAYER_MODELS = {
    'linear_elastic': {},
    'neo_hookean': {},
    'mooney_rivlin': {'c10': 0.4e6, 'c01': 0.1e6, 'bulk_modulus': 20e6},
    'j2_plasticity': {'yield_stress': 250e6, 'isotropic_hardening': 1e9, 'kinematic_hardening': 2e9},
    'norton_creep': {'creep_coefficient': 1e-28, 'creep_exponent': 3.0},
}
_LAYER_POINTS = 12
_LAYER_STEP = 1e-6


def _reduced_rows():
    """Rows of the 9-row F layout that hold the 2D reduced pairs."""
    from . import constitutive
    return [3 * i + j for i, j in constitutive.PAIRS]


def _layer_parameters(model, count):
    from . import constitutive
    youngs = 10e6 if model in constitutive.HYPERELASTIC else _STEEL[0]
    return constitutive.Parameters(youngs_modulus=np.full(count, youngs), poisson_ratio=np.full(count, 0.3),
                                   **_LAYER_MODELS[model])


def _evaluate(model, deformation):
    from . import constitutive
    count = len(deformation)
    return constitutive.evaluate(model, deformation, _layer_parameters(model, count),
                                 constitutive.initial_history(model, count), 1.0)


def _check_material_layer(results_by_name):
    from . import constitutive
    reduced_rows = _reduced_rows()
    rng = np.random.default_rng(2026)
    errors, details = {}, {}
    gamma = 0.5
    shear_f = constitutive.identity(constitutive.FULL, 1)
    shear_f[0, 1] = gamma
    parameters = _layer_parameters('neo_hookean', 1)
    _, mu = constitutive.lame(parameters.youngs_modulus, parameters.poisson_ratio)
    cauchy = constitutive.evaluate('neo_hookean', shear_f, parameters, {}, 0.0)[3][0]
    expected = float(mu[0]) * np.array([[gamma * gamma, gamma, 0.0], [gamma, 0.0, 0.0], [0.0, 0.0, 0.0]])
    errors['shear'] = float(np.abs(cauchy - expected).max()) / (float(mu[0]) * gamma)
    count = _LAYER_POINTS
    layout_error = tangent_error = 0.0
    for model in _LAYER_MODELS:
        strain = 0.1 if model in constitutive.HYPERELASTIC else 0.01
        planar = constitutive.identity(constitutive.REDUCED, count) + strain * rng.uniform(-1.0, 1.0, (count, 5))
        full = constitutive.identity(constitutive.FULL, count)
        full[:, reduced_rows] = planar
        first_r, moduli_r, _, cauchy_r = _evaluate(model, planar)
        first_f, moduli_f, _, cauchy_f = _evaluate(model, full)
        stress_scale = max(float(np.abs(first_r).max()), 1e-300)
        moduli_scale = max(float(np.abs(moduli_r).max()), 1e-300)
        others = [row for row in range(constitutive.FULL) if row not in reduced_rows]
        model_layout = max(float(np.abs(first_f[:, reduced_rows] - first_r).max()) / stress_scale,
                           float(np.abs(first_f[:, others]).max()) / stress_scale,
                           float(np.abs(cauchy_f - cauchy_r).max()) / stress_scale,
                           float(np.abs(moduli_f[:, reduced_rows][:, :, reduced_rows] - moduli_r).max())
                           / moduli_scale)
        general = constitutive.identity(constitutive.FULL, count) + strain * rng.uniform(-1.0, 1.0, (count, 9))
        moduli = _evaluate(model, general)[1]
        difference = np.empty_like(moduli)
        for column in range(constitutive.FULL):
            step = np.zeros(constitutive.FULL)
            step[column] = _LAYER_STEP
            difference[:, :, column] = (_evaluate(model, general + step)[0]
                                        - _evaluate(model, general - step)[0]) / (2.0 * _LAYER_STEP)
        model_tangent = float(np.abs(moduli - difference).max()) / max(float(np.abs(moduli).max()), 1e-300)
        details[model] = {'layout': model_layout, 'tangent': model_tangent}
        layout_error = max(layout_error, model_layout)
        tangent_error = max(tangent_error, model_tangent)
    errors['layout'], errors['tangent'] = layout_error, tangent_error
    return scaled_worst_result(errors, dict(_LAYER_TOLERANCES), **details)


# ---- nonlinear_solid_3d_norton_creep: constant traction 100 MPa on z_hi of the P1 bar (time_dependent, quasi_static,
# dt 1 s, 10 s), Norton A 1e-28, n 3. Uniaxial creep at constant stress: eps_c = A sigma^n t exactly (backward Euler at
# constant stress), u_z = (sigma / E + eps_c) z, u_x = (-nu sigma / E - eps_c / 2) x.
_CREEP_STRESS = 100e6
_CREEP_SETTINGS = {'material_model': 'norton_creep', 'creep_coefficient': 1e-28, 'creep_exponent': 3.0}
_CREEP_STEP = 1.0
_CREEP_DURATION = 10.0
_CREEP_TOLERANCE = 1e-6


def _creep_specs():
    return {'norton': _bar_spec('3D Norton creep, bar under constant stress', {**_CREEP_SETTINGS,
                                                                                'time_step': _CREEP_STEP},
                                [FeatureSpec('load', 'boundary_load', ['z_hi'],
                                             {'t_x': 0.0, 't_y': 0.0, 't_z': _CREEP_STRESS}),
                                 *_probes(('u_x', 'u_z', 'equivalent_creep_strain'))],
                                StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _CREEP_DURATION}))}


def _check_creep(results_by_name):
    youngs, poisson = (float32_value(value) for value in _STEEL)
    elastic = _CREEP_STRESS / youngs
    results = results_by_name['norton']
    times, creep = _series(results, 'equivalent_creep_strain')
    if times.size != int(round(_CREEP_DURATION / _CREEP_STEP)):
        return scaled_worst_result({'samples': math.inf}, {'samples': 1.0}, samples=times.size)
    expected = _creep_rate(_CREEP_SETTINGS, _CREEP_STRESS) * times
    scale = max(float(expected.max(initial=0.0)), elastic)
    u_x = _series(results, 'u_x')[1]
    u_z = _series(results, 'u_z')[1]
    errors = {'eps_c': float(np.abs(creep - expected).max()) / scale,
              'u_z': float(np.abs(u_z - (elastic + expected) * _BAR_POINT[2]).max()) / (scale * _BAR_POINT[2]),
              'u_x': float(np.abs(u_x - (-poisson * elastic - 0.5 * expected) * _BAR_POINT[0]).max())
              / (scale * _BAR_POINT[0])}
    return scaled_worst_result(errors, {name: _CREEP_TOLERANCE for name in errors}, times=times.tolist(),
                               measured=creep.tolist(), expected=expected.tolist())


# ---- nonlinear_solid_3d_wave_bar: a steel bar 10 x 1 x 1 mm, rollers on x_lo and the four sides (a 1D P-wave bar,
# modulus M = lambda + 2 mu), a traction sigma_0 = 100 MPa on x_hi from t = 0 (Heaviside), P2 h 0.25 mm, dt 20 ns.
# Before the reflection from x_lo returns (t < 2 L / c) the tip moves at the impedance velocity: u_tip = sigma_0 c t /
# M; checked at the samples nearest 0.5, 1 and 1.5 L / c within 3 % of sigma_0 L / M (dispersion of the step front),
# for newmark and generalized_alpha (rho_infinity 0.8). linear_elastic without contact: one tangent factorisation per
# run (the factor reuse of nonlinear_solid3d).
_WAVE_BAR = (10e-3, 1e-3, 1e-3)
_WAVE_CELL = 0.25e-3
_WAVE_DENSITY = 7850.0
_WAVE_STRESS = 100e6
_WAVE_STEP = 2e-8
_WAVE_DURATION = 2.8e-6
_WAVE_FRACTIONS = (0.5, 1.0, 1.5)
_WAVE_TOLERANCE = 3e-2


def _wave_specs():
    youngs, poisson = _STEEL
    specs = {}
    for scheme in ('newmark', 'generalized_alpha'):
        features = [FeatureSpec('rollers', 'roller', ['x_lo', 'y_lo', 'y_hi', 'z_lo', 'z_hi']),
                    FeatureSpec('step', 'boundary_load', ['x_hi'], {'t_x': _WAVE_STRESS, 't_y': 0.0, 't_z': 0.0}),
                    FeatureSpec('tip', 'solid_probe', [_POINT], {'component': 'u_x'})]
        specs[scheme] = _spec(
            f'3D step-loaded bar, {scheme}', _WAVE_BAR,
            {'discretization': 'quadratic', 'time_integration': scheme, 'time_step': _WAVE_STEP, 'rho_infinity': 0.8},
            features, {'youngs_modulus': youngs, 'poisson_ratio': poisson, 'rho': _WAVE_DENSITY}, _WAVE_CELL,
            StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _WAVE_DURATION}),
            geometry=[GeometrySpec(_POINT, 'point', {'x': _WAVE_BAR[0], 'y': 0.5 * _WAVE_BAR[1],
                                                     'z': 0.5 * _WAVE_BAR[2]})])
    return specs


def _check_wave(results_by_name):
    youngs, poisson = (float32_value(value) for value in _STEEL)
    modulus = youngs * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    speed = math.sqrt(modulus / _WAVE_DENSITY)
    transit = _WAVE_BAR[0] / speed
    scale = _WAVE_STRESS * _WAVE_BAR[0] / modulus
    errors, tolerances, details = {}, {}, {}
    for scheme, results in results_by_name.items():
        series = results.result(_PHYSICS, 'tip')
        times = np.asarray(series['t'], dtype=np.float64)
        values = np.asarray(series['values'], dtype=np.float64)
        if not times.size:
            errors[f'{scheme} samples'], tolerances[f'{scheme} samples'] = math.inf, 1.0
            continue
        for fraction in _WAVE_FRACTIONS:
            index = int(np.argmin(np.abs(times - fraction * transit)))
            expected = _WAVE_STRESS * speed * times[index] / modulus
            errors[f'{scheme} t = {fraction:g} L/c'] = abs(values[index] - expected) / scale
            tolerances[f'{scheme} t = {fraction:g} L/c'] = _WAVE_TOLERANCE
        details[scheme] = {'transit_time': transit, 'u_scale': scale}
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_3d_contact_patch: a 1 mm steel cube on the rigid plane z = 0 (normal +z), rollers on x_lo / y_lo,
# z_hi pushed down by delta = 1 um, linear_elastic: frictionless, so a uniaxial stress state sigma = E eps. P1 penalty
# (factor 100): the uniform penetration g = (E delta / L) / (eps + E / L), eps = 100 E / h, h = sqrt(4 A / sqrt 3) of
# the boundary triangles (A = cell^2 / 2), F_n = E (delta - g) / L x area within 1e-6 (the P1 lumped weights are the
# consistent ones). P2 augmented Lagrangian: no penetration left, F_n = E delta / L x area, pressure_max (corner
# recovery) and contact_area within 1e-3.
_PATCH = (1e-3, 1e-3, 1e-3)
_PATCH_CELL = 0.25e-3
_PATCH_PUSH = 1e-6
_PATCH_RUNS = {'p1_penalty': ('linear', 'penalty'), 'p2_augmented': ('quadratic', 'augmented_lagrangian')}
_PATCH_TOLERANCES = {'p1_penalty': 1e-6, 'p2_augmented': 1e-3}
_PATCH_FACTOR = 100.0


def _patch_specs():
    youngs, poisson = _STEEL
    specs = {}
    for run, (discretization, method) in _PATCH_RUNS.items():
        features = [FeatureSpec('symmetry', 'roller', ['x_lo', 'y_lo']),
                    FeatureSpec('push', 'displacement', ['z_hi'], {'u_x': None, 'u_y': None, 'u_z': -_PATCH_PUSH}),
                    FeatureSpec('floor', 'rigid_contact', ['z_lo'],
                                {'point_x': 0.0, 'point_y': 0.0, 'point_z': 0.0, 'normal_x': 0.0, 'normal_y': 0.0,
                                 'normal_z': 1.0, 'method': method, 'penalty_factor': _PATCH_FACTOR})]
        specs[run] = _spec(f'3D block pressed on a rigid plane ({run})', _PATCH,
                           {'discretization': discretization, 'tolerance': 1e-11, 'contact_tolerance': 1e-8},
                           features, {'youngs_modulus': youngs, 'poisson_ratio': poisson}, _PATCH_CELL,
                           StudySpec(type=STATIONARY_STUDY))
    return specs


def _check_patch(results_by_name):
    youngs = float32_value(_STEEL[0])
    length, area = _PATCH[2], _PATCH[0] * _PATCH[1]
    stiffness = youngs / length
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        table = results.result(_PHYSICS, 'floor')
        if run == 'p1_penalty':
            size = math.sqrt(4.0 * 0.5 * _PATCH_CELL ** 2 / math.sqrt(3.0))
            penalty = _PATCH_FACTOR * youngs / size
            penetration = stiffness * _PATCH_PUSH / (penalty + stiffness)
        else:
            penetration = 0.0
        pressure = stiffness * (_PATCH_PUSH - penetration)
        top = float(results.result(_PHYSICS, 'push')['F_z'])
        errors[f'{run} F_n'] = abs(float(table['F_n']) / (pressure * area) - 1.0)
        errors[f'{run} pressure_max'] = abs(float(table['pressure_max']) / pressure - 1.0)
        errors[f'{run} contact_area'] = abs(float(table['contact_area']) / area - 1.0)
        errors[f'{run} gap_min'] = abs(float(table['gap_min']) + penetration) / _PATCH_PUSH
        errors[f'{run} balance'] = abs(top + float(table['F_n'])) / (pressure * area)
        for item in ('F_n', 'pressure_max', 'contact_area', 'gap_min', 'balance'):
            tolerances[f'{run} {item}'] = _PATCH_TOLERANCES[run]
        details[run] = {'F_n': float(table['F_n']), 'expected_F_n': pressure * area, 'penetration': penetration,
                        'gap_min': float(table['gap_min']), 'pressure_max': float(table['pressure_max']),
                        'contact_area': float(table['contact_area']), 'top_F_z': top}
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_3d_hertz_contact (heavy, gmsh): a steel sphere R = 10 mm as an eighth (symmetry rollers on
# x_lo, y_lo; the centre plane z = R pushed down by 0.3 mm) on a rigid plane z = 0, linear elastic, P2 gmsh tetrahedra
# (2.5 mm, max_ratio 1.3) refined to 0.15 mm at the contact by size points on the sphere surface (a grid of spacing
# 0.3 mm over rho <= 2.1 mm; a = 1.8 mm), 2 load steps, augmented Lagrangian. The contact area is the lumped weight of
# the active nodes, so a carries about half an element ring at the front: h / a ~ 0.08 at the contact, not a whole
# sphere surface refined (0.4 mm there gave a 8.5 % high at 18k elements and 480 s of factorisations). Hertz with the
# measured load P = 4 F_n: a = (3 P R / (4 E*))^(1/3), p0 = 3 P / (2 pi a^2), E* = E / (1 - nu^2); a from the contact
# table's contact_area (pi a^2 / 4 of the eighth) within 8 %, pressure_max within 8 % (faceted sphere, finite body),
# the centre-plane reaction balancing F_n (1e-6). Skipped without gmsh.
_HERTZ_RADIUS = 10e-3
_HERTZ_PUSH = 0.3e-3
_HERTZ_SIZES = (2.5e-3, 0.15e-3)
_HERTZ_ZONE = 2.1e-3         # rho of the refined contact zone (size points every 2 x _HERTZ_SIZES[1])
_HERTZ_TOLERANCES = {'a': 8e-2, 'p0': 8e-2, 'balance': 1e-6}


def _hertz_specs():
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    youngs, poisson = _STEEL
    radius = _HERTZ_RADIUS
    fine = _HERTZ_SIZES[1]
    grid = np.arange(0.0, _HERTZ_ZONE + 0.5 * fine, 2.0 * fine)
    points = [[x, y, radius - math.sqrt(radius * radius - x * x - y * y), fine] for x in grid for y in grid
              if math.hypot(x, y) <= _HERTZ_ZONE]
    mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=_HERTZ_SIZES[0], max_ratio=1.3,
                    mesher='gmsh', size_points=[[float(value) for value in point] for point in points])
    features = [FeatureSpec('symmetry', 'roller', ['x_lo', 'y_lo']),
                FeatureSpec('push', 'displacement', ['z_hi'], {'u_x': None, 'u_y': None, 'u_z': -_HERTZ_PUSH}),
                FeatureSpec('floor', 'rigid_contact', ['ball'],
                            {'point_x': 0.0, 'point_y': 0.0, 'point_z': 0.0, 'normal_x': 0.0, 'normal_y': 0.0,
                             'normal_z': 1.0, 'method': 'augmented_lagrangian', 'penalty_factor': 100.0})]
    return {'augmented': _spec(
        'Hertz contact of a sphere on a rigid plane', (radius, radius, radius),
        {'discretization': 'quadratic', 'load_steps': 2, 'tolerance': 1e-9}, features,
        {'youngs_modulus': youngs, 'poisson_ratio': poisson}, None, StudySpec(type=STATIONARY_STUDY),
        geometry=[GeometrySpec('ball', 'sphere', {'cx': 0.0, 'cy': 0.0, 'cz': radius, 'r': radius})],
        selection=('ball',), mesh=mesh)}


def _check_hertz(results_by_name):
    if not results_by_name:
        return skip_result('gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)')
    youngs, poisson = (float32_value(value) for value in _STEEL)
    modulus = youngs / (1.0 - poisson * poisson)
    results = results_by_name['augmented']
    table = results.result(_PHYSICS, 'floor')
    normal_force = float(table['F_n'])
    load = 4.0 * normal_force
    radius = (3.0 * load * _HERTZ_RADIUS / (4.0 * modulus)) ** (1.0 / 3.0) if load > 0.0 else math.nan
    peak = 3.0 * load / (2.0 * math.pi * radius * radius)
    measured_radius = math.sqrt(4.0 * float(table['contact_area']) / math.pi)
    top = float(results.result(_PHYSICS, 'push')['F_z'])
    errors = {'a': abs(measured_radius / radius - 1.0), 'p0': abs(float(table['pressure_max']) / peak - 1.0),
              'balance': abs(top + normal_force) / abs(normal_force) if normal_force else math.inf}
    return scaled_worst_result(errors, dict(_HERTZ_TOLERANCES), F_n=normal_force, a_hertz=radius,
                               a_measured=measured_radius, p0_hertz=peak, pressure_max=float(table['pressure_max']),
                               gap_min=float(table['gap_min']), top_F_z=top)


NONLINEAR_SOLID_3D_CASES = (
    SelfTestCase(
        name='nonlinear_solid_3d_j2_cycle',
        label='Nonlinear solid 3D: J2 plasticity, tension and reverse compression (kinematic + isotropic hardening)',
        description=('A P1 tetrahedron bar strained to 0.5 % and back to -0.5 % (time_dependent quasi_static) and a P2 '
                     'stationary tension: stress, equivalent plastic strain, lateral displacement and the reaction '
                     f'against the uniaxial return map, within {_J2_TOLERANCE:g}. measured = error in tolerance '
                     'units, tolerance 1.'),
        specs=_j2_specs, check=_check_j2),
    SelfTestCase(
        name='nonlinear_solid_3d_hyperelastic_stretch',
        label='Nonlinear solid 3D: neo-Hookean and Mooney-Rivlin uniaxial stretch to 1.3',
        description=('A P1 tetrahedron bar stretched to 1.3 (stationary, 4 load steps): nominal axial force and '
                     'displacements against the principal-stretch formulas with the stress-free lateral stretch, '
                     f'within {_HYPER_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_hyper_specs, check=_check_hyper),
    SelfTestCase(
        name='nonlinear_solid_3d_material_layer',
        label='Nonlinear solid 3D: full-F material models (simple shear, 2D layout, consistent tangents)',
        description=('No model run: the neo-Hookean Cauchy stress of simple shear (1e-12), the 9-row P, A and sigma of '
                     'every model against the 2D reduced layout on planar F (1e-10), and every 9 x 9 tangent against '
                     'central differences of P on a general F (1e-6 of max |A|). measured = error in tolerance '
                     'units, tolerance 1.'),
        specs=no_runs, check=_check_material_layer),
    SelfTestCase(
        name='nonlinear_solid_3d_norton_creep',
        label='Nonlinear solid 3D: Norton creep under constant stress',
        description=('A P1 tetrahedron bar under a constant 100 MPa traction for 10 s (quasi_static steps of 1 s): '
                     'equivalent creep strain and displacements against eps = sigma / E + A sigma^n t, within '
                     f'{_CREEP_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_creep_specs, check=_check_creep),
    SelfTestCase(
        name='nonlinear_solid_3d_wave_bar',
        label='Nonlinear solid 3D: step-loaded bar, Newmark and generalized-alpha dynamics',
        description=('A 10 x 1 x 1 mm P2 bar on rollers, a 100 MPa step traction on x_hi (dt 20 ns): the tip '
                     'displacement against the 1D wave solution sigma c t / M before the reflection returns, within '
                     f'{_WAVE_TOLERANCE:g} of sigma L / M. measured = error in tolerance units, tolerance 1.'),
        specs=_wave_specs, check=_check_wave, heavy=True),
    SelfTestCase(
        name='nonlinear_solid_3d_contact_patch',
        label='Nonlinear solid 3D: block pressed on a rigid plane (P1 penalty, P2 augmented Lagrangian)',
        description=('A 1 mm cube on a frictionless rigid plane, its top pushed down 1 um: contact force, recovered '
                     'peak pressure, contact area, penetration and the top reaction against the uniaxial state (P1 '
                     'penalty with its exact penetration within 1e-6, P2 augmented Lagrangian within 1e-3). measured '
                     '= error in tolerance units, tolerance 1.'),
        specs=_patch_specs, check=_check_patch),
    SelfTestCase(
        name='nonlinear_solid_3d_hertz_contact',
        label='Nonlinear solid 3D: Hertz contact of a sphere on a rigid plane (augmented Lagrangian, gmsh)',
        description=('An eighth of a steel sphere R = 10 mm pushed 0.3 mm onto a rigid plane (P2 gmsh tetrahedra, '
                     '0.15 mm at the contact): '
                     'contact radius and peak pressure against Hertz for the measured load (8 %) and the support '
                     'reaction balancing the contact force; skipped without gmsh. measured = error in tolerance '
                     'units, tolerance 1.'),
        specs=_hertz_specs, check=_check_hertz, heavy=True),
)
