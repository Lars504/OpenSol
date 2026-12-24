"""Self-test of the times at which the solids of a time_dependent run take the temperature of heat_solid_thermal_strain
and the swelling of moisture_solid_swelling (coupling.StrainTerm; definition_nonlinear_solid registers it): insulated
bars that start away from the stress-free temperature, linear and nonlinear, 2D and 3D, against closed forms."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, with_exact_cg
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)
from .selftests_nonlinear_thermal import _uniaxial_cycle

# An insulated block starts at T0 + 20 K and is heated by 60 K per step for three steps, then cooled by 36 K (implicit
# Euler is exact there): rises 20, 80, 140, 200, 164 K at t = 0 .. 4 dt. All bars share the heat of their run.
# Samples: a linear solid without inertia at every one of these times; a nonlinear one at the ends of its steps, 20, 80,
# 140 K and the last at 164 K after a turn at 200 K; steps with inertia one interval behind, 20, 80, 140, 200 K.
# 'held' bars (rollers on both ends, sides free): sigma = E (-alpha dT - eps_in), eps_in from J2 plasticity (the 1D
#   return over 20, 80, 140, 200, 164 K; its yield at 200 K is lost when the last step skips that temperature) or from
#   Norton creep (1D backward Euler; the last step is two halves of dt / 2 that end at 200 and 164 K).
# 'ringing' bars (free) with the Newmark scheme: their longest period is 1/400 of the step, and in that limit (error
#   some 1e-6) a step turns the inertia force over, M a_n = -M a_(n-1), so K u_n = f_n - M a_n with M a_0 = f_0 from the
#   start temperature: u = alpha y x (20 + 20, 80 - 20, 140 + 20, 200 - 20) K. A start state without the temperature
#   would give 20, 80, 140, 200 K.
# 'pair': two blocks between rollers that touch after 50 K of expansion (contact_pair with an offset, 3D):
#   sigma = -E alpha (dT - 50 K).
_RISES = (20.0, 80.0, 140.0, 200.0, 164.0)
_STEP = 5e-4                   # s
_T0 = 300.0
_BAR = {'youngs_modulus': 200e9, 'poisson_ratio': 0.3, 'rho': 8000.0, 'alpha': 17e-6}
_THERMAL = {'k': 50.0, 'cp': 500.0}
_YIELD, _HARDENING = 250e6, (1e9, 2e9)      # Pa: yield stress, isotropic and kinematic modulus
_CREEP = (6e-26, 3.0)                       # Norton coefficient [1/(s Pa^3)] and exponent
_TOUCH = 50.0                               # K
_CELL = 0.5e-3
_TOLERANCE = 2e-5                           # float32 temperatures near 300 K against rises of 20 K
_EXPANSION, _HEAT = 'heat_solid_thermal_strain', 'heat'
_NEWTON = {'tolerance': 1e-11, 'max_iterations': 30}


def _solid(name, three_d, supports, records, nonlinear=True, **settings):
    type_name = ('nonlinear_solid' if nonlinear else 'solid_mechanics') + ('_3d' if three_d else '')
    options = {'discretization': 'linear', **({} if three_d else {'geometry': 'axisymmetric'})}
    if nonlinear:
        options.update(_NEWTON, time_step=_STEP)
    return PhysicsSpec(name, type_name, settings={**options, **settings}, features=[
        FeatureSpec('rollers', 'roller', supports),
        *(FeatureSpec(f'p_{component}', 'solid_probe', ['p'], {'component': component}) for component in records)])


def _heat(name=_HEAT, source=None, every=1, **settings):
    source = _heating(60.0) if source is None else source
    return PhysicsSpec(name, 'heat', settings={'T0': _T0, 'time_mode': 'transient', 'time_step': _STEP, **settings},
                       every=every, features=[
        FeatureSpec('start', 'initial_temperature', ['all'], {'temperature': _T0 + _RISES[0]}),
        FeatureSpec('source', 'heat_source', ['all'], {'Q': source})])


def _heating(kelvin) -> float:
    """Q [W/m^3] of a temperature rise per _STEP."""
    return _BAR['rho'] * _THERMAL['cp'] * kelvin / _STEP


def _model(title, size, physics, couplings, steps, kind, geometry=(), materials=None, duration=None):
    axes = 'xyz'[:len(size)]
    point = GeometrySpec('p', 'point', {axis: extent if axis == axes[-1] else 0.5 * extent
                                        for axis, extent in zip(axes, size)})
    mesh = (MeshSpec(name='mesh', mode='uniform', dx=_CELL) if kind is None
            else MeshSpec(name='mesh', kind=kind, mode='uniform', dx=_CELL, mesher='builtin'))
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(**{f'size_{axis}': extent for axis, extent in zip(axes, size)}),
        geometry=[point, *geometry],
        materials=materials or [MaterialSpec('steel', properties={**_BAR, **_THERMAL}, selection=['all'])],
        physics=physics, couplings=couplings, meshes=[mesh], solver_defaults=cpu_defaults(),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration or steps * _STEP}))


def _warmed(physics, source=_HEAT):
    return [CouplingSpec(f'warm_{solid.name}', _EXPANSION, source, solid.name) for solid in physics]


def _bars_spec(three_d):
    axis = 'z' if three_d else 'y'
    stress = f'stress_{axis}{axis}'
    base = ['x_lo', 'y_lo', 'z_lo'] if three_d else ['y_lo']
    held = [*base, f'{axis}_hi']
    newmark = {'time_integration': 'newmark', 'time_step': _STEP}
    solids = [
        _solid('linear', three_d, held, [stress], nonlinear=False),
        _solid('elastic', three_d, held, [stress]),
        _solid('linear_ringing', three_d, base, [f'u_{axis}'], nonlinear=False, **newmark),
        _solid('ringing', three_d, base, [f'u_{axis}'], **newmark)]
    size = (_CELL, _CELL, 3.0 * _CELL) if three_d else (1e-3, 1.5e-3)
    if three_d:
        solids.append(_solid('creeping', True, held, [stress], material_model='norton_creep',
                             creep_coefficient=_CREEP[0], creep_exponent=_CREEP[1]))
    else:
        plastic = _solid('plastic', False, held, [stress], material_model='j2_plasticity', yield_stress=_YIELD,
                         isotropic_hardening=_HARDENING[0], kinematic_hardening=_HARDENING[1])
        plastic.features += [
            FeatureSpec('work', 'solid_average', ['all'], {'component': 'inelastic_work_density'}),
            FeatureSpec('life', 'cycle_fatigue', ['all'], {
                'life_model': 'coffin_manson', 'cycle_period': 2.0 * _STEP, 'strain_measure': 'accumulated',
                'fatigue_ductility_coefficient': 0.3, 'fatigue_ductility_exponent': -0.6})]
        solids.append(plastic)
    cooling = _heating(_RISES[4] - _RISES[3])
    heat = _heat(source=f'where(t < {2.5 * _STEP}, {_heating(60.0)}, {cooling})', discretization='linear')
    return with_exact_cg(_model(f'bars heated in time ({"3D" if three_d else "2D"})', size, [heat, *solids],
                                _warmed(solids), 4, TETRAHEDRON_MESH if three_d else TRIANGLE_MESH),
                         [_HEAT])


def _pair_spec():
    blocks = [GeometrySpec(name, 'box', {'x0': 0.0, 'x1': _CELL, 'y0': 0.0, 'y1': _CELL, 'z0': low * _CELL,
                                         'z1': (low + 1) * _CELL}) for name, low in (('lower', 0), ('upper', 2))]
    materials = [MaterialSpec('gap', properties={'rho': _BAR['rho'], **_THERMAL}, selection=['all']),
                 MaterialSpec('steel', properties={**_BAR, **_THERMAL}, selection=['lower', 'upper'])]
    pair = _solid('pair', True, ['x_lo', 'y_lo', 'z_lo', 'z_hi'], ['stress_zz'], contact_tolerance=1e-9,
                  contact_iterations=60)
    opening = _BAR['alpha'] * _TOUCH * 2.0 * _CELL
    pair.features.append(FeatureSpec('touch', 'contact_pair', ['upper'], {
        'master': ['lower'], 'method': 'augmented_lagrangian', 'contact_offset': _CELL - opening,
        'friction_coefficient': 0.2}))
    heat = _heat(discretization='linear')
    return with_exact_cg(_model('two blocks heated into contact', (_CELL, _CELL, 3.0 * _CELL), [heat, pair],
                                _warmed([pair]), 3, TETRAHEDRON_MESH, blocks, materials), [_HEAT])


# 'window': the heat steps 2 dt (every 2) beside a physics that steps dt, the run ends after 5 dt, inside a window; the
# heat catches up at the end, and the held bar (tensor cells, no inertia) with it: 20, 80, 140, 170 K at 0, 2, 4, 5 dt
# with 30 K per dt.
def _window_spec():
    solid = PhysicsSpec('linear', 'solid_mechanics', settings={'geometry': 'axisymmetric'}, features=[
        FeatureSpec('rollers', 'roller', ['y_lo', 'y_hi']),
        FeatureSpec('p_stress_yy', 'solid_probe', ['p'], {'component': 'stress_yy'})])
    warm = _heat(source=_heating(30.0), every=2, time_step=2.0 * _STEP, geometry='axisymmetric')
    clock = _heat('clock', source=0.0, geometry='axisymmetric')
    spec = _model('heat stopped inside its window', (1e-3, 1.5e-3), [warm, clock, solid], _warmed([solid]), 5, None)
    return with_exact_cg(spec)


# 'wet': one step of a block whose water follows the air at once (a diffusion length far above its size): concentration
# S p_sat(T) x 0.2 at the start, x 0.6 after the step; u_y = beta C y, free.
_WATER = {'moisture_diffusivity': 1.0, 'moisture_solubility': 2e-7, 'moisture_swelling': 2e-4}
_HUMIDITIES = (0.2, 0.6)
_DRYING_T = 353.15


def _wet_spec():
    solids = [_solid(name, False, ['y_lo'], ['u_y'], nonlinear=name == 'nonlinear', **settings)
              for name, settings in (('linear', {}), ('nonlinear', {'time_step': 1.0}))]
    moisture = PhysicsSpec('moisture', 'moisture_transport', settings={
        'geometry': 'axisymmetric', 'temperature': _DRYING_T, 'initial_humidity': _HUMIDITIES[0], 'time_step': 1.0},
        features=[FeatureSpec('air', 'ambient_humidity', ['x_hi', 'y_hi'], {
            'relative_humidity': _HUMIDITIES[1], 'ambient_temperature': _DRYING_T})])
    spec = _model('block swelling in time', (1e-3, 1.5e-3), [moisture, *solids],
                  [CouplingSpec(f'swell_{solid.name}', 'moisture_solid_swelling', 'moisture', solid.name)
                   for solid in solids], 1, TRIANGLE_MESH, duration=1.0,
                  materials=[MaterialSpec('polymer', properties={**_BAR, **_WATER}, selection=['all'])])
    return with_exact_cg(spec, ['moisture'])


def _specs():
    return {'2d': _bars_spec(False), '3d': _bars_spec(True), 'pair': _pair_spec(), 'window': _window_spec(),
            'wet': _wet_spec()}


def _creep_stress(rises) -> np.ndarray:
    """Stress at the samples of the creeping bar (section comment): the 1D backward-Euler steps, each by bisection for
    the creep step."""
    youngs, alpha = float32_value(_BAR['youngs_modulus']), float32_value(_BAR['alpha'])
    creep, stresses = 0.0, []
    for duration, rise in zip((_STEP, _STEP, _STEP, 0.5 * _STEP, 0.5 * _STEP), rises):
        trial = youngs * (alpha * rise + creep)          # compression; creep shortens the bar (creep < 0)
        size, sign = abs(trial), math.copysign(1.0, trial)
        low, high = 0.0, size
        for _ in range(100):                             # of the stress size s: s + E dt A s^n = |trial|
            middle = 0.5 * (low + high)
            above = middle + youngs * duration * _CREEP[0] * middle ** _CREEP[1] > size
            low, high = (low, middle) if above else (middle, high)
        creep -= sign * (size - low) / youngs
        stresses.append(-sign * low)
    return np.array([*stresses[:3], stresses[4]])


def _check(results_by_name):
    checks = SubChecks()
    rises = np.array(_RISES)
    lagging, final = rises[:4], rises[[0, 1, 2, 4]]
    youngs, alpha = float32_value(_BAR['youngs_modulus']), float32_value(_BAR['alpha'])

    def compare(run, physics, feature, times, expected, tolerance=_TOLERANCE):
        series = results_by_name[run].result(physics, feature)
        at, values = (np.asarray(series[name], dtype=np.float64) for name in ('t', 'values'))
        times, expected = np.asarray(times, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        same = at.shape == times.shape and np.allclose(at, times, rtol=1e-9, atol=1e-12)
        checks.add_error(f'{run} {physics}: {feature}',
                         np.abs(values - expected).max() / np.abs(expected).max() if same else math.inf, tolerance,
                         times=at.tolist(), value=values.tolist(), expected=expected.tolist())

    ends = _STEP * np.arange(1, 5)
    every = _STEP * np.arange(5)
    for run, axis, length in (('2d', 'y', 1.5e-3), ('3d', 'z', 3.0 * _CELL)):
        stress, shift = f'p_stress_{axis}{axis}', f'p_u_{axis}'
        held = -youngs * alpha
        compare(run, 'linear', stress, every, held * rises)
        compare(run, 'elastic', stress, ends, held * final)
        ringing = alpha * length * (lagging + _RISES[0] * np.array([1.0, -1.0, 1.0, -1.0]))
        compare(run, 'ringing', shift, ends, ringing)
        compare(run, 'linear_ringing', shift, every, [0.0, *ringing])
    compare('3d', 'creeping', 'p_stress_zz', ends, _creep_stress(rises))
    rows = _uniaxial_cycle(-alpha * rises, np.full(5, _YIELD), youngs, *_HARDENING)
    sampled = rows[[0, 1, 2, 4]]
    compare('2d', 'plastic', 'p_stress_yy', ends, sampled[:, 0])
    compare('2d', 'plastic', 'work', ends, sampled[:, 3])
    checks.add_relative('2d plastic: strain of the last load cycle',
                        results_by_name['2d'].result('plastic', 'life')['change_per_cycle'], rows[4, 2] - rows[1, 2],
                        _TOLERANCE)
    checks.add_bound('2d plastic: yields at the skipped temperature', rows[4, 2] / rows[2, 2], 1.5, at_least=True)
    compare('pair', 'pair', 'p_stress_zz', ends[:3],
            [0.0, *(-youngs * alpha * (rise - _TOUCH) for rise in (80.0, 200.0))])
    compare('window', 'linear', 'p_stress_yy', [0.0, 2 * _STEP, 4 * _STEP, 5 * _STEP],
            -youngs * alpha * np.array([20.0, 80.0, 140.0, 170.0]))
    from ..moisture.laws import saturation_pressure
    swelling = (float32_value(_WATER['moisture_swelling']) * float32_value(_WATER['moisture_solubility'])
                * saturation_pressure(_DRYING_T) * np.array(_HUMIDITIES))
    compare('wet', 'linear', 'p_u_y', [0.0, 1.0], swelling * 1.5e-3)
    compare('wet', 'nonlinear', 'p_u_y', [1.0], swelling[1:] * 1.5e-3)
    return checks.result()


THERMAL_TIMING_CASES = (
    SelfTestCase(
        name='solid_heat_in_time',
        label='Solids heated and swelling in time: start value, final value, path of the last step',
        description=('Bars on insulated heat that starts 20 K above the stress-free temperature: stress of held '
                     'linear, elastic, plastic (J2) and creeping (Norton) bars, displacement of free bars under '
                     'Newmark steps, two blocks heated into contact, a heat physics stopped inside its window and a '
                     'block taking up water, 2D and 3D, at every sample against closed forms or the 1D scheme of the '
                     f'law; also the plastic work and the strain of the last fatigue cycle ({_TOLERANCE:g}).'),
        specs=_specs, check=_check),
)
