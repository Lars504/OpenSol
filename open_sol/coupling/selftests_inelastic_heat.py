"""Self-test of solid_heat_inelastic_work (definitions_inelastic_heat.py registers it): insulated bars that heat up by
their own plastic work and creep against scalar integrations written here, and the refusals of the coupling. The
material constants are made up for the test, no data."""
import math

import numpy as np

from ..core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ..model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result, with_exact_cg
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

_SOLID, _HEAT = 'solid', 'heat'
_WORK_HEAT, _THERMAL_STRAIN = 'solid_heat_inelastic_work', 'heat_solid_thermal_strain'
_CELL = 0.5e-3                                # [m]
_T0 = 293.15                                  # [K] = the default of heat and of the solids
_STEP = 0.125                                 # [s] solid time step
_RHO, _CP, _K = 1000.0, 1000.0, 50.0          # rho cp = 1e6 J/(m^3 K)

# 'pulled': axisymmetric J2 bar, sides free, pulled to 4 % at a varying speed and held for the last steps. It expands
# (alpha) and its yield stress falls with the temperature it gives itself, beside a constant heat_source of heat, so
# the source of the coupling adds up with it. Everything is uniform and P1 exact; the staggered scheme per step k:
# the solid sees the rise after heat step k - 1, heat step k the work of solid step k - 1:
# rise_k = rise_(k-1) + (Q dt + beta (w_(k-1) - w_(k-2))) / (rho cp).
# 'creeping': Norton bar of tetrahedra under a load that grows with t, beta = 1, heat steps of two solid steps
# (every 2): the heat of its own window, so rise = w / (rho cp) at the end of every heat step, without the lag.
_BAR = (1e-3, 2e-3)
_STEEL = (200e9, 0.3)
_ALPHA = 17e-6
_YIELD, _HARDENING, _SOFTENING = 400e6, 2e9, 1e-3
_STRAIN, _PULL_TIME, _DURATION = 0.04, 1.0, 1.25
_FRACTION, _SOURCE = 0.9, 4e6                 # beta; heat_source [W/m^3]
_CREEP_RATE, _CREEP_EXPONENT, _LOAD = 0.1, 3.0, 100e6   # strain rate [1/s] at the stress _LOAD [Pa]
_WORK_TOLERANCE = 2e-6                        # Newton at 1e-11, float32 material arrays and samples
_RISE_TOLERANCE = 5e-6                        # float32 temperatures near 320 K (steps of 3e-5 K) over a rise > 5 K


def _spec(run):
    creeping = run == 'creeping'
    size = (_CELL, _CELL, _BAR[1]) if creeping else _BAR
    axes = 'xyz'[:len(size)]
    point = tuple(0.5 * length for length in size)
    settings = {'discretization': 'linear', 'tolerance': 1e-11, 'max_iterations': 30, 'time_step': _STEP}
    heat = {'T0': _T0, 'discretization': 'linear', 'time_mode': 'transient',
            'time_step': _STEP * (2 if creeping else 1)}
    heat_features = [FeatureSpec('temperature', 'temperature_probe', ['p'])]
    couplings = [CouplingSpec('work_heat', _WORK_HEAT, _SOLID, _HEAT,
                              params={'taylor_quinney_fraction': 1.0 if creeping else _FRACTION})]
    if creeping:
        settings.update(material_model='norton_creep', creep_coefficient=_CREEP_RATE / _LOAD ** _CREEP_EXPONENT,
                        creep_exponent=_CREEP_EXPONENT)
        features = [FeatureSpec('base', 'roller', [f'{axis}_lo' for axis in axes]),
                    FeatureSpec('pull', 'boundary_load', ['z_hi'], {'t_z': f'{_LOAD!r}*t'})]
    else:
        settings.update(geometry='axisymmetric', material_model='j2_plasticity', yield_stress=_YIELD,
                        isotropic_hardening=_HARDENING, yield_stress_factor=f'1 - {_SOFTENING!r}*(T - {_T0!r})')
        heat['geometry'] = 'axisymmetric'
        features = [FeatureSpec('base', 'roller', ['y_lo']),
                    FeatureSpec('pull', 'displacement', ['y_hi'],
                                {'u_y': f'{_STRAIN * _BAR[1]!r}*min(t, {_PULL_TIME!r})**2'})]
        heat_features.append(FeatureSpec('lamp', 'heat_source', ['all'], {'Q': _SOURCE}))
        couplings.append(CouplingSpec('expansion', _THERMAL_STRAIN, _HEAT, _SOLID))
    features.append(FeatureSpec('work', 'solid_average', ['all'], {'component': 'inelastic_work_density'}))
    return with_exact_cg(ModelSpec(
        title=f'Self-test: heat of inelastic work ({run})',
        domain=DomainSpec(**{f'size_{axis}': length for axis, length in zip(axes, size)}),
        geometry=[GeometrySpec('p', 'point', dict(zip(axes, point)))],
        materials=[MaterialSpec('metal', properties={'youngs_modulus': _STEEL[0], 'poisson_ratio': _STEEL[1],
                                                     'alpha': _ALPHA, 'rho': _RHO, 'cp': _CP, 'k': _K},
                                selection=['all'])],
        physics=[PhysicsSpec(_SOLID, 'nonlinear_solid_3d' if creeping else 'nonlinear_solid', settings=settings,
                             features=features),
                 PhysicsSpec(_HEAT, 'heat', settings=heat, features=heat_features, every=2 if creeping else 1)],
        couplings=couplings,
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if creeping else TRIANGLE_MESH, mode='uniform', dx=_CELL,
                         mesher='builtin')],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _DURATION})), (_HEAT,))


def _pulled(times) -> tuple:
    """(work density, temperature rise) after every step of the staggered scheme with the uniaxial return map."""
    youngs, alpha = float32_value(_STEEL[0]), float32_value(_ALPHA)
    capacity = float32_value(_RHO) * float32_value(_CP)
    plastic = work = previous = rise = 0.0
    works, rises = [], []
    for time in times:
        strain = _STRAIN * min(time, _PULL_TIME) ** 2 - alpha * rise
        yield_stress = _YIELD * (1.0 - _SOFTENING * rise) + _HARDENING * plastic
        step = max(youngs * (strain - plastic) - yield_stress, 0.0) / (youngs + _HARDENING)
        rise += (_SOURCE * _STEP + _FRACTION * (work - previous)) / capacity
        previous = work
        work += (yield_stress + 0.5 * _HARDENING * step) * step
        plastic += step
        works.append(work)
        rises.append(rise)
    return np.array(works), np.array(rises)


def _creeping(times) -> tuple:
    """(work density after every solid step, temperature rise after every second one)."""
    stress = _LOAD * times
    works = np.cumsum(stress * _CREEP_RATE * times ** _CREEP_EXPONENT * _STEP)
    return works, works[1::2] / (float32_value(_RHO) * float32_value(_CP))


def _refused() -> list:
    """Names of the misuses validation lets through (expected: none)."""
    from ..model.schema import get_registry
    from ..model.validate import validate
    registry = get_registry()

    def messages(change):
        spec = _spec('pulled')
        change(spec)
        return [issue.message for issue in validate(spec, registry) if issue.level == 'error']

    def stationary(spec):
        spec.study = StudySpec(type=STATIONARY_STUDY)

    def twice(spec):
        spec.couplings.append(CouplingSpec('again', _WORK_HEAT, _SOLID, _HEAT))

    def rare_heat(spec):
        spec.physics_by_name(_HEAT).every = 2
        spec.couplings[0].every = 1

    def planar_heat(spec):
        spec.physics_by_name(_HEAT).settings['geometry'] = 'planar'

    expected = {'stationary': (stationary, 'needs a time_dependent'), 'twice': (twice, 'count twice'),
                'rare heat': (rare_heat, 'would be lost'), 'planar heat': (planar_heat, 'axisymmetric')}
    missed = [name for name, (change, text) in expected.items()
              if not any(text in message for message in messages(change))]
    return missed + [f'refused: {message}' for message in messages(lambda spec: None)]


def _check(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for run, solve in (('pulled', _pulled), ('creeping', _creeping)):
        results = results_by_name[run]
        works, temperatures = (results.result(physics, name) for physics, name in
                               ((_SOLID, 'work'), (_HEAT, 'temperature')))
        times = np.asarray(works['t'], dtype=np.float64)
        expected_work, expected_rise = solve(times)
        rise = np.asarray(temperatures['values'], dtype=np.float64) - _T0
        if times.size != round(_DURATION / _STEP) or rise.size != expected_rise.size:
            errors[f'{run} samples'], tolerances[f'{run} samples'] = math.inf, 1.0
            continue
        work = np.asarray(works['values'], dtype=np.float64)
        for name, value, reference, tolerance in (('work', work, expected_work, _WORK_TOLERANCE),
                                                  ('rise', rise, expected_rise, _RISE_TOLERANCE)):
            errors[f'{run} {name}'] = float(np.abs(value - reference).max() / np.abs(reference).max())
            tolerances[f'{run} {name}'] = tolerance
        details[run] = {'times': times.tolist(), 'work': work.tolist(), 'rise': rise.tolist(),
                        'expected_rise': expected_rise.tolist()}
    missed = _refused()
    errors['refusals'], tolerances['refusals'] = float(len(missed)), 0.5
    return scaled_worst_result(errors, tolerances, missed=missed, **details)


INELASTIC_HEAT_CASES = (
    SelfTestCase(
        name='inelastic_heat_bars', label='Heat of plastic work and creep in insulated bars',
        description=('Two insulated P1 bars heated by their own inelastic work: a J2 bar (axisymmetric triangles) '
                     'pulled at a varying speed, whose yield stress and expansion follow that temperature, beside a '
                     'constant heat source, against the scalar staggered scheme; a Norton creep bar of tetrahedra '
                     'under a growing load with heat steps of two solid steps, rho cp dT = work at the end of each. '
                     f'Work within {_WORK_TOLERANCE:g} and temperature rise within {_RISE_TOLERANCE:g} of their '
                     'largest value (float32 storage, not calibrated); validation refuses a stationary study, a '
                     'second coupling of the pair, transfers more frequent than the heat steps and mixed geometries. '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=lambda: {run: _spec(run) for run in ('pulled', 'creeping')}, check=_check),
)
