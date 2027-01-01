"""Self-tests of the nonlinear_solid type (definition_nonlinear_solid registers them), each against a closed form:
J2 plasticity with isotropic + kinematic hardening through a tension / reverse-compression cycle (uniaxial return map),
neo-Hookean and Mooney-Rivlin uniaxial stretch (principal-stretch formulas), Norton and Garofalo creep under constant
stress, a step-loaded bar (1D wave: tip displacement before the reflection returns) with Newmark and generalised-alpha,
a sweep that continues from the previous value (the same return map), a motion that starts from the static equilibrium
(plane strain Hooke), and Hertz contact of a cylinder on a rigid plane
(penalty and augmented Lagrangian)."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           ParameterSpec, PhysicsSpec, RefinementSpec, StudySpec, SweepSpec)

_PHYSICS = 'structure'
_TYPE = 'nonlinear_solid'   # = definition_nonlinear_solid.NONLINEAR_SOLID_TYPE_NAME (selftests import no definition)
_POINT = 'p'


def _spec(title, size, settings, features, properties, cell, study, geometry=(), selection=('all',), mesh=None):
    """One nonlinear_solid model on a uniform triangle mesh of `cell` (or on `mesh`), cpu backend."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=[MaterialSpec('solid', properties=dict(properties), selection=list(selection))],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings=dict(settings), features=list(features))],
        meshes=[mesh or MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell)],
        solver_defaults=cpu_defaults(), study=study)


def _probes(components):
    return [FeatureSpec(f'{name}_p', 'solid_probe', [_POINT], {'component': name}) for name in components]


def _series(results, name) -> tuple:
    series = results.result(_PHYSICS, f'{name}_p')
    return np.asarray(series['t'], dtype=np.float64), np.asarray(series['values'], dtype=np.float64)


# ---- axisymmetric bar (r <= R, 0 <= z <= L): roller on z = 0 (y_lo), the axis on x_lo; P1 triangles hold the
# homogeneous uniaxial states of these cases exactly (u_r linear in r, u_z linear in z)
_BAR = (1e-3, 2e-3)          # R, L [m]
_BAR_CELL = 0.5e-3
_BAR_POINT = (0.6e-3, 1.5e-3)
_STEEL = (200e9, 0.3)
_BAR_SETTINGS = {'geometry': 'axisymmetric', 'discretization': 'linear', 'tolerance': 1e-11, 'max_iterations': 30}


def _bar_spec(title, settings, features, study, properties=None):
    youngs, poisson = _STEEL
    return _spec(title, _BAR, {**_BAR_SETTINGS, **settings}, [FeatureSpec('base', 'roller', ['y_lo'])] + features,
                 properties or {'youngs_modulus': youngs, 'poisson_ratio': poisson}, _BAR_CELL, study,
                 geometry=[GeometrySpec(_POINT, 'point', {'x': _BAR_POINT[0], 'y': _BAR_POINT[1]})])


# ---- nonlinear_solid_j2_cycle: J2 with yield 250 MPa, H_iso 1 GPa, H_kin 2 GPa. 'cycle' (time_dependent,
# quasi_static, dt 0.25 s): axial strain eps(t) = eps_max min(t, 2 - t) to 0.5 % and back to -0.5 % (t = 3 s); 'tension'
# (stationary, 4 load steps) to eps_max. The uniaxial backward-Euler return of the same strain samples is exact for
# linear hardening: sigma, eps_p, alpha and u_r = (-nu sigma / E - eps_p / 2) r at the probe, the axial reaction
# sigma pi R^2 of the tension and (reaction_history) of every step of the cycle.
_J2_SETTINGS = {'material_model': 'j2_plasticity', 'yield_stress': 250e6, 'isotropic_hardening': 1e9,
                'kinematic_hardening': 2e9}
_J2_STRAIN = 5e-3
_J2_STEP = 0.25
_J2_DURATION = 3.0
_J2_TOLERANCE = 1e-6


def _j2_specs():
    length = _BAR[1]
    stretch = _J2_STRAIN * length
    cycle = _bar_spec('J2 plasticity, axisymmetric bar, tension-compression cycle',
                      {**_J2_SETTINGS, 'time_step': _J2_STEP},
                      [FeatureSpec('pull', 'displacement', ['y_hi'], {'u_x': None, 'u_y': f'{stretch!r}*min(t, 2 - t)'}),
                       FeatureSpec('forces', 'reaction_history'),
                       *_probes(('stress_yy', 'equivalent_plastic_strain', 'u_x'))],
                      StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _J2_DURATION}))
    tension = _bar_spec('J2 plasticity, axisymmetric bar, stationary tension', {**_J2_SETTINGS, 'load_steps': 4},
                        [FeatureSpec('pull', 'displacement', ['y_hi'], {'u_x': None, 'u_y': stretch}),
                         *_probes(('stress_yy', 'equivalent_plastic_strain'))],
                        StudySpec(type=STATIONARY_STUDY))
    return {'cycle': cycle, 'tension': tension}


def uniaxial_j2(strains, youngs, yield_stress, isotropic, kinematic) -> np.ndarray:
    """(n, 3) [stress, plastic strain, equivalent plastic strain] of the 1D backward-Euler return over strain samples."""
    plastic = equivalent = back = 0.0
    rows = []
    for strain in strains:
        trial = youngs * (strain - plastic)
        relative = trial - back
        overstress = abs(relative) - (yield_stress + isotropic * equivalent)
        stress = trial
        if overstress > 0.0:
            increment = overstress / (youngs + isotropic + kinematic)
            sign = math.copysign(1.0, relative)
            plastic += increment * sign
            equivalent += increment
            back += kinematic * increment * sign
            stress = trial - youngs * increment * sign
        rows.append((stress, plastic, equivalent))
    return np.array(rows)


def _check_j2(results_by_name):
    youngs, poisson = (float32_value(value) for value in _STEEL)
    hardening = (_J2_SETTINGS['yield_stress'], _J2_SETTINGS['isotropic_hardening'], _J2_SETTINGS['kinematic_hardening'])
    yield_stress = hardening[0]
    errors, tolerances, details = {}, {}, {}
    times, stress = _series(results_by_name['cycle'], 'stress_yy')
    expected = uniaxial_j2(_J2_STRAIN * np.minimum(times, 2.0 - times), youngs, *hardening)
    _, equivalent = _series(results_by_name['cycle'], 'equivalent_plastic_strain')
    _, radial = _series(results_by_name['cycle'], 'u_x')
    expected_radial = (-poisson * expected[:, 0] / youngs - 0.5 * expected[:, 1]) * _BAR_POINT[0]
    steps = int(round(_J2_DURATION / _J2_STEP))
    if times.size != steps:
        errors['cycle samples'], tolerances['cycle samples'] = math.inf, 1.0
    else:
        errors['cycle stress'] = float(np.abs(stress - expected[:, 0]).max()) / yield_stress
        errors['cycle eps_p'] = float(np.abs(equivalent - expected[:, 2]).max()) / _J2_STRAIN
        errors['cycle u_r'] = float(np.abs(radial - expected_radial).max()) / (_J2_STRAIN * _BAR_POINT[0])
        history = results_by_name['cycle'].result(_PHYSICS, 'forces')   # the force of every step, not of the last only
        force = np.array([row[history['columns'].index('pull_F_y')] for row in history['rows']])
        section = math.pi * _BAR[0] ** 2
        errors['cycle force'] = (float(np.abs(force / section - expected[:, 0]).max()) / yield_stress
                                 if force.size == steps else math.inf)
        tolerances.update({'cycle force': _J2_TOLERANCE, 'cycle stress': _J2_TOLERANCE,
                           'cycle eps_p': _J2_TOLERANCE, 'cycle u_r': _J2_TOLERANCE})
    final = uniaxial_j2([_J2_STRAIN], youngs, *hardening)[-1]
    table = results_by_name['tension'].result(_PHYSICS, 'pull')
    force = float(table['F_y'])
    expected_force = final[0] * math.pi * _BAR[0] ** 2
    errors['tension reaction'] = abs(force / expected_force - 1.0)
    errors['tension eps_p'] = abs(_series(results_by_name['tension'], 'equivalent_plastic_strain')[1][-1]
                                  - final[2]) / _J2_STRAIN
    tolerances.update({'tension reaction': _J2_TOLERANCE, 'tension eps_p': _J2_TOLERANCE})
    details.update(times=times.tolist(), measured_stress=stress.tolist(), expected_stress=expected[:, 0].tolist(),
                   force=force, expected_force=expected_force)
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_continued_sweep: the bar and law of nonlinear_solid_j2_cycle, stationary, in a sweep of its axial
# strain that starts every value from the previous one's state (continue_previous): up, back through two values that
# come twice, and up again. One load step per value: the backward-Euler return of the same strain samples; a sweep of
# independent values would give the same stress wherever the strain is the same.
_SWEEP_STRAINS = (_J2_STRAIN, 0.0, -_J2_STRAIN, 0.0, _J2_STRAIN)


def _continued_sweep_specs():
    model = _bar_spec('J2 plasticity, axisymmetric bar, continued sweep', {**_J2_SETTINGS, 'load_steps': 1},
                      [FeatureSpec('pull', 'displacement', ['y_hi'], {'u_x': None, 'u_y': f'strain*{_BAR[1]!r}'})],
                      StudySpec(type=STATIONARY_STUDY,
                                sweep=SweepSpec('strain', list(_SWEEP_STRAINS), continue_previous=True)))
    model.parameters = [ParameterSpec('strain', _J2_STRAIN)]
    model.derived_values = [DerivedValueSpec('force', 'F_y', operation='last', source=f'{_PHYSICS}.pull')]
    return {'sweep': model}


def _check_continued_sweep(results_by_name):
    youngs = float32_value(_STEEL[0])
    measured = np.asarray(results_by_name['sweep'].sweep()['derived']['force'], dtype=np.float64)
    expected = uniaxial_j2(_SWEEP_STRAINS, youngs, _J2_SETTINGS['yield_stress'], _J2_SETTINGS['isotropic_hardening'],
                           _J2_SETTINGS['kinematic_hardening'])[:, 0] * math.pi * _BAR[0] ** 2
    error = float(np.abs(measured - expected).max() / np.abs(expected).max())
    return scaled_worst_result({'force': error}, {'force': _J2_TOLERANCE}, measured_force=measured.tolist(),
                               expected_force=expected.tolist())


# ---- nonlinear_solid_hyperelastic_stretch: stationary uniaxial stretch lambda = 1.3 of the axisymmetric bar (4 load
# steps), compressible neo-Hookean (E 10 MPa, nu 0.45) and Mooney-Rivlin (c10 0.4, c01 0.1, kappa 20 MPa). The lateral
# stretch l_t solves P_r(l_t) = 0 (bisection); checks the nominal axial force P_z pi R^2 and u_r, u_z at the probe.
_STRETCH = 1.3
_RUBBER = (10e6, 0.45)
_MOONEY = {'c10': 0.4e6, 'c01': 0.1e6, 'kappa': 20e6}
_HYPER_TOLERANCE = 1e-6


def _hyper_specs():
    youngs, poisson = _RUBBER
    specs = {}
    for model, extra in (('neo_hookean', {}), ('mooney_rivlin', _MOONEY)):
        specs[model] = _bar_spec(
            f'{model} uniaxial stretch, axisymmetric bar', {'material_model': model, 'load_steps': 4, **extra},
            [FeatureSpec('pull', 'displacement', ['y_hi'], {'u_x': None, 'u_y': (_STRETCH - 1.0) * _BAR[1]}),
             *_probes(('u_x', 'u_y'))], StudySpec(type=STATIONARY_STUDY),
            properties={'youngs_modulus': youngs, 'poisson_ratio': poisson})
    return specs


def _neo_hookean_nominal(stretches, youngs, poisson) -> np.ndarray:
    """Principal nominal stresses mu (l - 1 / l) + lambda ln J / l."""
    stretches = np.asarray(stretches, dtype=np.float64)
    shear = youngs / (2.0 * (1.0 + poisson))
    lame = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    volume = np.prod(stretches)
    return shear * (stretches - 1.0 / stretches) + lame * math.log(volume) / stretches


def _mooney_nominal(stretches, c10, c01, kappa) -> np.ndarray:
    """Principal nominal stresses J sigma_i / l_i of the decoupled Mooney-Rivlin solid: sigma_i = 2 / J [c10 (lb_i^2 -
    I1b / 3) + c01 (I1b lb_i^2 - lb_i^4 - 2 I2b / 3)] + kappa (J - 1), lb = J^(-1/3) l."""
    stretches = np.asarray(stretches, dtype=np.float64)
    volume = float(np.prod(stretches))
    bar = volume ** (-1.0 / 3.0) * stretches
    squares = bar ** 2
    first = squares.sum()
    second = 0.5 * (first ** 2 - (squares ** 2).sum())
    cauchy = (2.0 / volume * (c10 * (squares - first / 3.0) + c01 * (first * squares - squares ** 2 - 2.0 * second / 3.0))
              + kappa * (volume - 1.0))
    return cauchy * volume / stretches


def _lateral_stretch(nominal) -> float:
    """l_t with nominal([l_t, stretch, l_t])[0] = 0 (bisection on [0.2, 1.5])."""
    low, high = 0.2, 1.5
    for _ in range(200):
        middle = 0.5 * (low + high)
        if nominal(middle) > 0.0:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)


def _check_hyper(results_by_name):
    youngs, poisson = (float32_value(value) for value in _RUBBER)
    laws = {'neo_hookean': lambda stretches: _neo_hookean_nominal(stretches, youngs, poisson),
            'mooney_rivlin': lambda stretches: _mooney_nominal(stretches, _MOONEY['c10'], _MOONEY['c01'],
                                                               _MOONEY['kappa'])}
    errors, tolerances, details = {}, {}, {}
    for model, law in laws.items():
        lateral = _lateral_stretch(lambda value: law([value, _STRETCH, value])[0])
        axial = law([lateral, _STRETCH, lateral])[1]
        results = results_by_name[model]
        force = float(results.result(_PHYSICS, 'pull')['F_y'])
        expected_force = axial * math.pi * _BAR[0] ** 2
        u_r = _series(results, 'u_x')[1][-1]
        u_z = _series(results, 'u_y')[1][-1]
        errors[f'{model} force'] = abs(force / expected_force - 1.0)
        errors[f'{model} u_r'] = abs(u_r - (lateral - 1.0) * _BAR_POINT[0]) / ((_STRETCH - 1.0) * _BAR_POINT[0])
        errors[f'{model} u_z'] = abs(u_z - (_STRETCH - 1.0) * _BAR_POINT[1]) / ((_STRETCH - 1.0) * _BAR_POINT[1])
        for item in ('force', 'u_r', 'u_z'):
            tolerances[f'{model} {item}'] = _HYPER_TOLERANCE
        details[model] = {'lateral_stretch': lateral, 'force': force, 'expected_force': expected_force}
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_creep: constant axial traction 100 MPa on the axisymmetric bar (time_dependent, quasi_static, dt
# 1 s, 10 s). Uniaxial creep at constant stress: eps_c = f(sigma) t exactly (backward Euler at constant stress), u_z =
# (sigma / E + eps_c) z, u_r = (-nu sigma / E - eps_c / 2) r; Norton f = A sigma^n (A 1e-28, n 3), Garofalo f = A
# sinh(sigma / sigma_ref)^n (A 1e-5 1/s, n 2, sigma_ref 50 MPa).
_CREEP_STRESS = 100e6
_CREEP_RUNS = {'norton': {'material_model': 'norton_creep', 'creep_coefficient': 1e-28, 'creep_exponent': 3.0},
               'garofalo': {'material_model': 'garofalo_creep', 'creep_coefficient': 1e-5, 'creep_exponent': 2.0,
                            'creep_reference_stress': 50e6}}
_CREEP_STEP = 1.0
_CREEP_DURATION = 10.0
_CREEP_TOLERANCE = 1e-6


def _creep_specs():
    return {run: _bar_spec(f'{run} creep, axisymmetric bar under constant stress', {**settings,
                                                                                    'time_step': _CREEP_STEP},
                           [FeatureSpec('load', 'boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': _CREEP_STRESS}),
                            *_probes(('u_x', 'u_y', 'equivalent_creep_strain'))],
                           StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _CREEP_DURATION}))
            for run, settings in _CREEP_RUNS.items()}


def _creep_rate(settings, stress) -> float:
    coefficient, exponent = settings['creep_coefficient'], settings['creep_exponent']
    if settings['material_model'] == 'norton_creep':
        return coefficient * stress ** exponent
    return coefficient * math.sinh(stress / settings['creep_reference_stress']) ** exponent


def _check_creep(results_by_name):
    youngs, poisson = (float32_value(value) for value in _STEEL)
    elastic = _CREEP_STRESS / youngs
    errors, tolerances, details = {}, {}, {}
    for run, settings in _CREEP_RUNS.items():
        results = results_by_name[run]
        times, creep = _series(results, 'equivalent_creep_strain')
        expected = _creep_rate(settings, _CREEP_STRESS) * times
        scale = max(float(expected.max(initial=0.0)), elastic)
        u_r = _series(results, 'u_x')[1]
        u_z = _series(results, 'u_y')[1]
        if times.size != int(round(_CREEP_DURATION / _CREEP_STEP)):
            errors[f'{run} samples'], tolerances[f'{run} samples'] = math.inf, 1.0
            continue
        errors[f'{run} eps_c'] = float(np.abs(creep - expected).max()) / scale
        errors[f'{run} u_z'] = float(np.abs(u_z - (elastic + expected) * _BAR_POINT[1]).max()) / (scale * _BAR_POINT[1])
        errors[f'{run} u_r'] = float(np.abs(u_r - (-poisson * elastic - 0.5 * expected) * _BAR_POINT[0]).max()) / (
            scale * _BAR_POINT[0])
        for item in ('eps_c', 'u_z', 'u_r'):
            tolerances[f'{run} {item}'] = _CREEP_TOLERANCE
        details[run] = {'times': times.tolist(), 'measured': creep.tolist(), 'expected': expected.tolist()}
    return scaled_worst_result(errors, tolerances, **details)


# ---- nonlinear_solid_wave_bar: a plane-strain steel bar 10 x 1 mm, u_x = 0 on x_lo, rollers on y_lo / y_hi (a 1D
# P-wave bar, modulus M = lambda + 2 mu), a traction sigma_0 = 100 MPa on x_hi from t = 0 (Heaviside), P2 h 0.5 mm,
# dt 40 ns (~43 steps per L / c). Before the reflection from x_lo returns (t < 2 L / c) the tip moves at the impedance
# velocity: u_tip = sigma_0 c t / M. Checked at the samples nearest 0.5, 1 and 1.5 L / c within 3 % of sigma_0 L / M
# (dispersion of the step front), for newmark and generalized_alpha (rho_infinity 0.8).
# Turning loss (no model run): a free neo-Hookean unit square and cube set spinning about z at w0 with rayleigh_beta.
# Per volume the damping takes 4 beta (lambda + mu) w^2 sin^2(theta) out of a rigid turn (turning_loss.py), so
# dw/dtheta = -c sin^2(theta), c = 24 beta (lambda + mu) / rho, and w = w0 - c (theta / 2 - sin(2 theta) / 4) at the
# angle theta reached. The recorded loss against that and against the kinetic energy that is gone, within 1 % of the
# energy at the start; the warning is there, and gone with rayleigh_beta 0.
_WAVE_BAR = (10e-3, 1e-3)
_WAVE_CELL = 0.5e-3
_WAVE_DENSITY = 7850.0
_WAVE_STRESS = 100e6
_WAVE_STEP = 4e-8
_WAVE_DURATION = 2.8e-6
_WAVE_FRACTIONS = (0.5, 1.0, 1.5)
_WAVE_TOLERANCE = 3e-2
_SPIN = {'youngs': 1e6, 'poisson': 0.3, 'rho': 1000.0, 'beta': 1e-3, 'rate': 2.0, 'step': 0.02, 'steps': 10}
_SPIN_TOLERANCE = 1e-2


def _spinning_body(dimension, beta) -> tuple:
    """(share of the kinetic energy gone, recorded turning loss as such a share, angle reached, warnings)."""
    from ...fem.domain import TriangleDomain
    from ...fem.domain3d import TetrahedronDomain
    from ...fem.mesh import build_triangle_mesh
    from ...fem.mesh3d import structured_box_mesh
    from .nonlinear_solid import NonlinearSolidPhysics
    from .nonlinear_solid3d import NonlinearSolid3DPhysics
    if dimension == 2:
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
        mesh = build_triangle_mesh(corners, np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]),
                                   window=(0.0, 0.0, 1.0, 1.0))
        domain, solid = TriangleDomain(mesh, backend='cpu'), NonlinearSolidPhysics
    else:
        domain = TetrahedronDomain(structured_box_mesh(*[np.linspace(0.0, 1.0, 2)] * 3), backend='cpu')
        solid = NonlinearSolid3DPhysics
    body = solid(domain, material_model='neo_hookean', discretization='linear', stepping=True,
                 time_integration='newmark', time_step=_SPIN['step'], rayleigh_beta=beta)
    for name, value in (('youngs_modulus', _SPIN['youngs']), ('poisson_ratio', _SPIN['poisson']),
                        ('rho', _SPIN['rho'])):
        domain.materials.assign(name, None, value)
    body.system.rigid_motions_allowed = True
    body.finalize()
    arms = (body.system.dofs if dimension == 2 else body.system.full).dof_points() - 0.5
    velocity = np.zeros_like(arms)
    velocity[:, 0], velocity[:, 1] = -_SPIN['rate'] * arms[:, 1], _SPIN['rate'] * arms[:, 0]
    body._v = velocity.ravel()

    def kinetic():
        return 0.5 * float(body._v @ (body._mass[1] @ body._v))
    start = kinetic()
    for index in range(_SPIN['steps']):
        body.step(index * _SPIN['step'], _SPIN['step'])
    now = arms + body._u.reshape(arms.shape)
    angle = math.atan2(float(np.sum(arms[:, 0] * now[:, 1] - arms[:, 1] * now[:, 0])),
                       float(np.sum(arms[:, :2] * now[:, :2])))
    loss = 0.0 if body._turning_loss is None else body._turning_loss.energy
    return 1.0 - kinetic() / start, loss / start, angle, body.runtime_warnings


def _turning_errors() -> dict:
    youngs, poisson = _SPIN['youngs'], _SPIN['poisson']
    decay = 24.0 * _SPIN['beta'] * youngs / (2.0 * (1.0 + poisson) * (1.0 - 2.0 * poisson)) / _SPIN['rho']
    errors = {}
    for dimension in (2, 3):
        gone, loss, angle, warned = _spinning_body(dimension, _SPIN['beta'])
        rate = 1.0 - decay * (0.5 * angle - 0.25 * math.sin(2.0 * angle)) / _SPIN['rate']
        errors[f'{dimension}D turning loss, formula'] = abs(loss - (1.0 - rate * rate))
        errors[f'{dimension}D turning loss, kinetic energy'] = abs(loss - gone)
        errors[f'{dimension}D turning loss, warning'] = 0.0 if len(warned) == 1 and loss > 0.1 else math.inf
    errors['no warning without rayleigh_beta'] = math.inf if _spinning_body(2, 0.0)[3] else 0.0
    return errors


def _wave_specs():
    youngs, poisson = _STEEL
    specs = {}
    for scheme in ('newmark', 'generalized_alpha'):
        features = [FeatureSpec('anchor', 'roller', ['x_lo']), FeatureSpec('sides', 'roller', ['y_lo', 'y_hi']),
                    FeatureSpec('step', 'boundary_load', ['x_hi'], {'t_x': _WAVE_STRESS, 't_y': 0.0}),
                    FeatureSpec('tip', 'solid_probe', [_POINT], {'component': 'u_x'})]
        specs[scheme] = _spec(
            f'step-loaded bar, {scheme}', _WAVE_BAR,
            {'discretization': 'quadratic', 'time_integration': scheme, 'time_step': _WAVE_STEP, 'rho_infinity': 0.8},
            features, {'youngs_modulus': youngs, 'poisson_ratio': poisson, 'rho': _WAVE_DENSITY}, _WAVE_CELL,
            StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _WAVE_DURATION}),
            geometry=[GeometrySpec(_POINT, 'point', {'x': _WAVE_BAR[0], 'y': 0.5 * _WAVE_BAR[1]})])
    return specs


def _check_wave(results_by_name):
    youngs, poisson = (float32_value(value) for value in _STEEL)
    modulus = youngs * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    speed = math.sqrt(modulus / _WAVE_DENSITY)
    transit = _WAVE_BAR[0] / speed
    scale = _WAVE_STRESS * _WAVE_BAR[0] / modulus
    errors, details = _turning_errors(), {}
    tolerances = {name: _SPIN_TOLERANCE for name in errors}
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


# ---- nonlinear_solid_equilibrium_start: a warm plane-strain plate pulled along x at both ends, without any support but
# u_x = u_y = 0 at one point and u_y = 0 at another (no force on either: silent). Newmark from initial_state
# static_equilibrium: it stays where Hooke's law puts it, u_x = ((1 - nu^2) sigma / E + (1 + nu) alpha dT) x and
# u_y = (1 + nu) (alpha dT - nu sigma / E) y, at the speed 0 (against the speed of sound x strain of a plate that starts
# undeformed).
_REST_PLATE = (4e-3, 2e-3)
_REST_CELL = 1e-3
_REST_STRESS = 100e6
_REST_WARMING = (1e-5, 50.0)   # 1/K, K
_REST_STEP = 0.2e-6
_REST_TOLERANCE = 1e-6


def _rest_specs():
    youngs, poisson = _STEEL
    size_x, size_y = _REST_PLATE
    features = [FeatureSpec('corner', 'point_constraint', ['corner_point'], {'u_x': 0.0, 'u_y': 0.0}),
                FeatureSpec('level', 'point_constraint', ['level_point'], {'u_x': None, 'u_y': 0.0}),
                FeatureSpec('right', 'boundary_load', ['x_hi'], {'t_x': _REST_STRESS, 't_y': 0.0}),
                FeatureSpec('left', 'boundary_load', ['x_lo'], {'t_x': -_REST_STRESS, 't_y': 0.0}),
                FeatureSpec('warm', 'temperature_change', ['all'], {'delta_T': _REST_WARMING[1]}),
                *_probes(('u_x', 'u_y', 'v_x'))]
    return {'plate': _spec(
        'motion from the static equilibrium', _REST_PLATE,
        {'discretization': 'linear', 'time_integration': 'newmark', 'time_step': _REST_STEP, 'tolerance': 1e-11,
         'initial_state': 'static_equilibrium'},
        features, {'youngs_modulus': youngs, 'poisson_ratio': poisson, 'rho': _WAVE_DENSITY,
                   'alpha': _REST_WARMING[0]}, _REST_CELL,
        StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 10 * _REST_STEP}),
        geometry=[GeometrySpec('corner_point', 'point', {'x': 0.0, 'y': 0.0}),
                  GeometrySpec('level_point', 'point', {'x': size_x, 'y': 0.0}),
                  GeometrySpec(_POINT, 'point', {'x': size_x, 'y': size_y})])}


def _check_rest(results_by_name):
    results = results_by_name['plate']
    youngs, poisson = (float32_value(value) for value in _STEEL)
    warming, elastic = float32_value(_REST_WARMING[0]) * _REST_WARMING[1], _REST_STRESS / youngs
    strain_x = (1.0 - poisson ** 2) * elastic + (1.0 + poisson) * warming
    strain_y = (1.0 + poisson) * (warming - poisson * elastic)
    expected = {'u_x': strain_x * _REST_PLATE[0], 'u_y': strain_y * _REST_PLATE[1], 'v_x': 0.0}
    scale = {'u_x': expected['u_x'], 'u_y': expected['u_x'], 'v_x': math.sqrt(youngs / _WAVE_DENSITY) * strain_x}
    errors = {}
    for name, value in expected.items():
        samples = _series(results, name)[1]
        errors[name] = float(np.max(np.abs(samples - value))) / scale[name] if samples.size else math.inf
    told = [text for text in results.warnings if 'point' in text or 'shock' in text]
    errors['false alarms'] = float(len(told))
    return scaled_worst_result(errors, {name: _REST_TOLERANCE for name in errors}, told=told)


# ---- nonlinear_solid_hertz_contact: a plane-strain steel cylinder R = 10 mm (quarter disk: symmetry roller on
# x_lo, the centre plane y = R pushed down by 0.15 mm) on a rigid plane y = 0, linear elastic, P2 h 80 um at the contact
# (x <= 1.3 mm, 0.4 mm deep; a = 0.96 mm) and 1 mm elsewhere, 4 load steps. Hertz with the measured load P = 2 F_n
# (whole cylinder per m): half-width a = sqrt(4 P R / (pi E*)), peak
# pressure p0 = 2 P / (pi a), E* = E / (1 - nu^2); the contact table's contact_length (a of the half model) within 5 %,
# pressure_max within 3 %, and the centre-plane reaction balancing F_n (1e-6). Runs: penalty and augmented_lagrangian,
# both at the feature's default factor 100.
_HERTZ_RADIUS = 10e-3
_HERTZ_CELLS = (1e-3, 0.08e-3)     # m, triangle size away from / in the contact zone
_HERTZ_ZONE = (1.3e-3, 0.4e-3)     # m, width and height of the zone on the plane
_HERTZ_PUSH = 0.15e-3
_HERTZ_RUNS = {'penalty': {'method': 'penalty', 'penalty_factor': 100.0},
               'augmented': {'method': 'augmented_lagrangian', 'penalty_factor': 100.0}}
_HERTZ_TOLERANCES = {'a': 5e-2, 'p0': 3e-2, 'balance': 1e-6}


def _hertz_specs():
    youngs, poisson = _STEEL
    radius = _HERTZ_RADIUS
    coarse, fine = _HERTZ_CELLS
    zone_width, zone_height = _HERTZ_ZONE
    specs = {}
    for run, contact in _HERTZ_RUNS.items():
        features = [FeatureSpec('symmetry', 'roller', ['x_lo']),
                    FeatureSpec('push', 'displacement', ['y_hi'], {'u_x': None, 'u_y': -_HERTZ_PUSH}),
                    FeatureSpec('floor', 'rigid_contact', ['disk'],
                                {'point_x': 0.0, 'point_y': 0.0, 'normal_x': 0.0, 'normal_y': 1.0, **contact})]
        specs[run] = _spec(
            f'Hertz contact of a cylinder on a rigid plane ({run})', (radius, radius),
            {'discretization': 'quadratic', 'load_steps': 4, 'tolerance': 1e-9}, features,
            {'youngs_modulus': youngs, 'poisson_ratio': poisson}, None, StudySpec(type=STATIONARY_STUDY),
            geometry=[GeometrySpec('disk', 'circle', {'cx': 0.0, 'cy': radius, 'r': radius}),
                      GeometrySpec('zone', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': zone_width, 'y1': zone_height})],
            selection=('disk',),
            mesh=MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=coarse,
                          refinements=[RefinementSpec('zone', fine)]))
    return specs


def _check_hertz(results_by_name):
    youngs, poisson = (float32_value(value) for value in _STEEL)
    plane_modulus = youngs / (1.0 - poisson * poisson)
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        table = results.result(_PHYSICS, 'floor')
        normal_force = float(table['F_n'])
        load = 2.0 * normal_force
        half_width = math.sqrt(4.0 * load * _HERTZ_RADIUS / (math.pi * plane_modulus)) if load > 0.0 else math.nan
        peak = 2.0 * load / (math.pi * half_width)
        top = float(results.result(_PHYSICS, 'push')['F_y'])
        errors[f'{run} a'] = abs(float(table['contact_length']) / half_width - 1.0)
        errors[f'{run} p0'] = abs(float(table['pressure_max']) / peak - 1.0)
        errors[f'{run} balance'] = abs(top + normal_force) / abs(normal_force) if normal_force else math.inf
        for item in ('a', 'p0', 'balance'):
            tolerances[f'{run} {item}'] = _HERTZ_TOLERANCES[item]
        details[run] = {'F_n': normal_force, 'a_hertz': half_width, 'p0_hertz': peak,
                        'contact_length': float(table['contact_length']), 'pressure_max': float(table['pressure_max']),
                        'gap_min': float(table['gap_min']), 'top_F_y': top}
    return scaled_worst_result(errors, tolerances, **details)


NONLINEAR_SOLID_CASES = (
    SelfTestCase(
        name='nonlinear_solid_j2_cycle',
        label='Nonlinear solid: J2 plasticity, tension and reverse compression (kinematic + isotropic hardening)',
        description=('An axisymmetric P1 bar strained to 0.5 % and back to -0.5 % (time_dependent quasi_static) and a '
                     'stationary tension: stress, equivalent plastic strain, radial displacement and the axial '
                     f'reaction against the uniaxial return map, within {_J2_TOLERANCE:g}. measured = error in '
                     'tolerance units, tolerance 1.'),
        specs=_j2_specs, check=_check_j2),
    SelfTestCase(
        name='nonlinear_solid_continued_sweep',
        label='Nonlinear solid: hysteresis of a sweep that continues from the previous value (J2 plasticity)',
        description=('An axisymmetric P1 bar in a stationary sweep of its axial strain, 0.5 %, 0, -0.5 %, 0, 0.5 %, '
                     'each value from the state of the one before: the axial force against the uniaxial return map '
                     f'over that strain history, within {_J2_TOLERANCE:g}. measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=_continued_sweep_specs, check=_check_continued_sweep),
    SelfTestCase(
        name='nonlinear_solid_hyperelastic_stretch',
        label='Nonlinear solid: neo-Hookean and Mooney-Rivlin uniaxial stretch to 1.3',
        description=('An axisymmetric P1 bar stretched to 1.3 (stationary, 4 load steps): nominal axial force and '
                     'displacements against the principal-stretch formulas with the stress-free lateral stretch, '
                     f'within {_HYPER_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_hyper_specs, check=_check_hyper),
    SelfTestCase(
        name='nonlinear_solid_creep',
        label='Nonlinear solid: Norton and Garofalo creep under constant stress',
        description=('An axisymmetric P1 bar under a constant 100 MPa traction for 10 s (quasi_static steps of 1 s): '
                     'equivalent creep strain and displacements against eps = sigma / E + f(sigma) t, within '
                     f'{_CREEP_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_creep_specs, check=_check_creep),
    SelfTestCase(
        name='nonlinear_solid_wave_bar',
        label='Nonlinear solid: step-loaded bar, Newmark and generalized-alpha dynamics',
        description=('A 10 x 1 mm plane-strain bar held at x_lo, rollers on its sides, a 100 MPa step traction on '
                     'x_hi (P2, dt 40 ns): the tip displacement against the 1D wave solution sigma c t / M before the '
                     f'reflection returns, within {_WAVE_TOLERANCE:g} of sigma L / M. A free spinning square and cube '
                     '(neo-Hookean): the energy that rayleigh_beta takes out of the rotation against its closed form '
                     f'({_SPIN_TOLERANCE:g} of the start) and its warning. measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=_wave_specs, check=_check_wave),
    SelfTestCase(
        name='nonlinear_solid_equilibrium_start',
        label='Nonlinear solid: motion that starts from the static equilibrium, body held by points',
        description=('A warm plane-strain plate pulled at both ends, held by point_constraint features only, with '
                     'Newmark dynamics from initial_state static_equilibrium (10 steps): it stays at the displacement '
                     "of Hooke's law without moving, and no warning tells of a shock or of a loaded point; within "
                     f'{_REST_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_rest_specs, check=_check_rest),
    SelfTestCase(
        name='nonlinear_solid_hertz_contact',
        label='Nonlinear solid: Hertz contact of a cylinder on a rigid plane (penalty, augmented Lagrangian)',
        description=('A plane-strain steel quarter disk R = 10 mm pushed 0.15 mm onto a rigid plane (P2, h 80 um at the '
                     'contact): contact half-width and peak pressure against Hertz for the measured load (5 %, 3 %) and the '
                     'support reaction balancing the contact force. measured = error in tolerance units, tolerance '
                     '1.'),
        specs=_hertz_specs, check=_check_hertz),
)
