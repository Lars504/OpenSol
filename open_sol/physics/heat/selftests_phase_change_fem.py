"""Self-tests of phase_change on element meshes (linear triangles, planar and axisymmetric, and builtin tetrahedra): the
per-node lumped enthalpy of FEMHeatPhysics / FEMHeatPhysics3D. heat_phase_change_fem_box: an insulated box heated
uniformly, H(T_end) = H(T0) + Q t / rho exactly at every node (the lumped capacity and the consistent load share the
row sums of the P1 mass), and a box melted by 60 % from two sides in one step, whose energy balance closes only when
that step is solved; heat_phase_change_fem_stefan: one-phase Neumann melting of a bar of tetrahedra from a held
wall against the similarity solution (on triangles: examples/heat/stefan_melting_front_triangles). Registered by
definition.register."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_phase_change import (BOX, BOX_ENERGY, BOX_STEP, BOX_STEPS, CAPACITY, CONDUCTIVITY, DENSITY,
                                     HEAT_TYPE_NAME, LATENT, MELT_T, PHYSICS_NAME, START_T, _fraction, _invert,
                                     _material, _phase_feature)

LINEAR = 'linear'
# ---- heat_phase_change_fem_box: the tensor case's box (BOX, BOX_ENERGY, ...) on P1 elements of BOX / 2 ----
BOX_TOLERANCE = 5e-5               # of the rise (fractions absolute): exact up to float32 T
# run 'sides': SIDES_CELLS^2 x 2 triangles, equal fluxes into x_lo and y_lo, one step that melts SIDES_MELT of the box if
# it were all at T_pc (the front crosses several nodes: a step that is not solved misses tens of % of the heat)
SIDES_LENGTH = 5e-3                # m
SIDES_CELLS = 8
SIDES_MELT = 0.6
SIDES_ENERGY = CAPACITY * (MELT_T - START_T) + SIDES_MELT * LATENT          # J/kg
SIDES_STEP = SIDES_LENGTH ** 2 * DENSITY * CAPACITY / CONDUCTIVITY          # s: one diffusion time of the solid (12.5)

# ---- heat_phase_change_fem_stefan: a bar along x, x_lo held at WALL_T, the rest insulated ----
STEFAN_LAMBDA = 0.5                # similarity constant: front s = 2 lambda sqrt(a t)
STEFAN_NUMBER = math.sqrt(math.pi) * STEFAN_LAMBDA * math.exp(STEFAN_LAMBDA ** 2) * math.erf(STEFAN_LAMBDA)  # 0.5923
STEFAN_INTERVAL = 0.5              # K, dT: the solid starts at T_pc - dT / 2 (liquid fraction 0)
WALL_T = MELT_T + STEFAN_NUMBER * LATENT / CAPACITY   # ~359.2 K
STEFAN_START_T = MELT_T - 0.5 * STEFAN_INTERVAL
DIFFUSIVITY = CONDUCTIVITY / (DENSITY * CAPACITY)     # 2e-6 m^2/s
STEFAN_DURATION = 0.5              # s: the front at 2 lambda sqrt(a t) = 1 mm
STEFAN_STEP = 0.01                 # s (50 steps)
STEFAN_LENGTH = 2e-3               # m: twice the final front
TETRAHEDRON_CELL = 50e-6           # m: builtin Kuhn cubes, one across the bar (20 across the melt)
STEFAN_PROBES = (0.2e-3, 0.4e-3, 0.6e-3)   # m: liquid probes at t_end
# implicit Euler (first order in dt), P1 at h = s / 20, the smoothed interval (dT / dT_wall ~ 1 %) and the staircase of
# the per-node front: ~1 % expected
STEFAN_TOLERANCE = 0.03            # over T_w - T_m


def _box_settings(geometry=None):
    settings = {'T0': START_T, 'time_mode': 'transient', 'time_step': BOX_STEP, 'discretization': LINEAR}
    return settings if geometry is None else {**settings, 'geometry': geometry}


def _box_features():
    power_density = DENSITY * BOX_ENERGY / (BOX_STEPS * BOX_STEP)
    return [FeatureSpec('source', 'heat_source', ['all'], {'Q': power_density}), _phase_feature()]


def _box_triangles(geometry):
    """BOX x BOX on P1 triangles of BOX / 2 (axisymmetric: r in [0, BOX])."""
    return ModelSpec(
        title=f'Self-test: uniformly heated box melting on triangles ({geometry or "planar"})',
        domain=DomainSpec(size_x=BOX, size_y=BOX), materials=[_material()],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings=_box_settings(geometry),
                             features=_box_features())],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.5 * BOX)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': BOX_STEPS * BOX_STEP}),
        derived_values=[DerivedValueSpec('T_mean', 'T', [], 'mean'),
                        DerivedValueSpec('fraction_mean', 'phase_indicator', [], 'mean')])


def _box_tetrahedra():
    """BOX^3 on builtin P1 tetrahedra of BOX / 2, probes at the centre node and inside an element."""
    points = {'centre': (0.5, 0.5, 0.5), 'inner': (0.25, 0.25, 0.75)}
    return ModelSpec(
        title='Self-test: uniformly heated box melting on tetrahedra',
        domain=DomainSpec(size_x=BOX, size_y=BOX, size_z=BOX), materials=[_material()],
        geometry=[GeometrySpec(f'{name}_point', 'point', {'x': x * BOX, 'y': y * BOX, 'z': z * BOX})
                  for name, (x, y, z) in points.items()],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings=_box_settings(),
                             features=_box_features() + [FeatureSpec(name, 'temperature_probe', [f'{name}_point'])
                                                         for name in points])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=0.5 * BOX, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': BOX_STEPS * BOX_STEP}))


def _box_heated_sides():
    """SIDES_LENGTH^2 on P1 triangles, SIDES_ENERGY per kg through x_lo and y_lo in one step."""
    flux = DENSITY * SIDES_ENERGY * SIDES_LENGTH / (2.0 * SIDES_STEP)
    return ModelSpec(
        title='Self-test: box melting from two sides in one step (triangles)',
        domain=DomainSpec(size_x=SIDES_LENGTH, size_y=SIDES_LENGTH), materials=[_material()],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings={**_box_settings(), 'time_step': SIDES_STEP},
                             features=[FeatureSpec('inflow', 'heat_flux', ['x_lo', 'y_lo'], {'flux': flux}),
                                       _phase_feature()])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=SIDES_LENGTH / SIDES_CELLS)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': SIDES_STEP}),
        derived_values=[DerivedValueSpec('T_mean', 'T', [], 'mean'),
                        DerivedValueSpec('fraction_mean', 'phase_indicator', [], 'mean')])


def _box_runs():
    return {'triangles': _box_triangles(None), 'axisymmetric': _box_triangles('axisymmetric'),
            'tetrahedra': _box_tetrahedra(), 'sides': _box_heated_sides()}


def _last(results, feature) -> float:
    values = np.asarray(results.result(PHYSICS_NAME, feature)['values'], dtype=np.float64)
    return float(values[-1]) if values.size else math.nan


def _check_box(results_by_name):
    """Triangles: T_mean and the mean phase_indicator, tetrahedra: both probes (and alpha of their T) against the exact
    enthalpy inversion; sides: cp (T_mean - T0) + L fraction_mean against the heat put in (the means of linear elements
    are those of the lumped nodes). error = the largest |T - T_exact| / (T_exact - T0), fraction deviation or share of that
    heat."""
    expected = _invert(BOX_ENERGY)
    expected_fraction = float(_fraction(expected)[0])
    errors, measured = {}, {}
    for run in ('triangles', 'axisymmetric'):
        derived = results_by_name[run].summary()['derived']
        temperature, fraction = float(derived['T_mean']), float(derived['fraction_mean'])
        measured[run] = {'T_K': temperature, 'fraction': fraction}
        errors[f'{run}_T'] = abs(temperature - expected) / (expected - START_T)
        errors[f'{run}_fraction'] = abs(fraction - expected_fraction)
    for probe in ('centre', 'inner'):
        temperature = _last(results_by_name['tetrahedra'], probe)
        measured[f'tetrahedra_{probe}'] = {'T_K': temperature}
        errors[f'tetrahedra_{probe}_T'] = abs(temperature - expected) / (expected - START_T)
    derived = results_by_name['sides'].summary()['derived']
    temperature, fraction = float(derived['T_mean']), float(derived['fraction_mean'])
    measured['sides'] = {'T_K': temperature, 'fraction': fraction}
    errors['sides_heat'] = abs((CAPACITY * (temperature - START_T) + LATENT * fraction) / SIDES_ENERGY - 1.0)
    error = max(errors.values()) if all(math.isfinite(value) for value in errors.values()) else math.inf
    return {'measured': measured['triangles']['T_K'], 'expected': expected, 'error': error, 'tolerance': BOX_TOLERANCE,
            'details': {'errors': errors, 'measured': measured, 'expected_fraction': expected_fraction}}


# ---- one-phase Stefan ----
def _stefan_settings():
    return {'T0': STEFAN_START_T, 'time_mode': 'transient', 'time_step': STEFAN_STEP, 'discretization': LINEAR}


def _stefan_features():
    features = [FeatureSpec('hot_wall', 'temperature', ['x_lo'], {'temperature': WALL_T}),
                FeatureSpec('melting', 'phase_change', ['all'],
                            {'T_pc': MELT_T, 'dT': STEFAN_INTERVAL, 'L': LATENT})]
    return features + [FeatureSpec(f'probe_{index}', 'temperature_probe', [f'probe_{index}_point'])
                       for index in range(len(STEFAN_PROBES))]


def _stefan_material():
    return MaterialSpec('wax', properties={'k': CONDUCTIVITY, 'rho': DENSITY, 'cp': CAPACITY}, selection=['all'])


def _stefan_tetrahedra():
    side = TETRAHEDRON_CELL
    return ModelSpec(
        title='Self-test: one-phase Stefan melting along a bar of linear tetrahedra',
        domain=DomainSpec(size_x=STEFAN_LENGTH, size_y=side, size_z=side), materials=[_stefan_material()],
        geometry=[GeometrySpec(f'probe_{index}_point', 'point', {'x': x, 'y': 0.5 * side, 'z': 0.5 * side})
                  for index, x in enumerate(STEFAN_PROBES)],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings=_stefan_settings(), features=_stefan_features())],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=side, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': STEFAN_DURATION}))


def _stefan_theta(x) -> float:
    """(T - T_m) / (T_w - T_m) of Neumann's liquid at x, t_end (0 beyond the front)."""
    scale = 2.0 * math.sqrt(DIFFUSIVITY * STEFAN_DURATION)
    return max(0.0, 1.0 - math.erf(x / scale) / math.erf(STEFAN_LAMBDA))


def _check_stefan(results_by_name):
    """The liquid probes as (T - T_m) / (T_w - T_m) against the erf profile; error = the largest deviation (measured:
    the probe nearest the front)."""
    results = results_by_name['tetrahedra']
    expected = [_stefan_theta(x) for x in STEFAN_PROBES]
    measured = [(_last(results, f'probe_{index}') - MELT_T) / (WALL_T - MELT_T) for index in range(len(STEFAN_PROBES))]
    errors = [abs(theta - reference) for theta, reference in zip(measured, expected)]
    error = max(errors) if all(math.isfinite(value) for value in errors) else math.inf
    return {'measured': measured[-1], 'expected': expected[-1], 'error': error, 'tolerance': STEFAN_TOLERANCE,
            'details': {'probes_m': list(STEFAN_PROBES), 'errors': errors, 'theta': measured,
                        'expected_theta': expected, 'stefan_number': STEFAN_NUMBER, 'wall_T': WALL_T}}


PHASE_CHANGE_FEM_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_phase_change_fem_box', label='Heat FEM: latent heat in a uniformly heated box (per-node enthalpy)',
        description=('Transient heat with phase_change on linear elements of BOX / 2 (cpu): the insulated '
                     f'{BOX * 1e6:g} um box of heat_phase_change (T_pc = {MELT_T:g} K, dT = 2 K, L = {LATENT:g} J/kg, '
                     f'rho = {DENSITY:g}, cp = {CAPACITY:g}, T0 = {START_T:g} K, uniform Q for {BOX_STEPS} steps of '
                     f'{BOX_STEP:g} s) on planar triangles, axisymmetric triangles and builtin tetrahedra. The lumped '
                     'capacity and latent heat of a node and its consistent load are all the row sum of the P1 mass, '
                     'so every node solves H(T_end) = H(T0) + Q t / rho exactly (300.5 K, liquid fraction 0.84375) '
                     'and the stiffness sees a uniform T. Read: T_mean and the mean phase_indicator (triangles), two '
                     'node probes (tetrahedra). A fourth run melts an insulated '
                     f'{SIDES_LENGTH * 1e3:g} mm box ({SIDES_CELLS} x {SIDES_CELLS} x 2 triangles) from two sides by '
                     f'{100 * SIDES_MELT:g} % in one step of {SIDES_STEP:g} s: cp (T_mean - T0) + L fraction_mean is '
                     'the heat put in. error = the largest deviation over the rise (fractions absolute) or over that heat; '
                     f'tolerance {BOX_TOLERANCE:g}.'),
        specs=_box_runs, check=_check_box),
    SelfTestCase(
        name='heat_phase_change_fem_stefan', label='Heat FEM: one-phase Stefan melting on tetrahedra',
        description=('Transient heat with phase_change on linear tetrahedra (cpu): a solid bar '
                     f'{STEFAN_LENGTH * 1e3:g} mm long (k = {CONDUCTIVITY:g}, rho = {DENSITY:g}, cp = {CAPACITY:g}, '
                     f'L = {LATENT:g} J/kg, T_pc = {MELT_T:g} K, dT = {STEFAN_INTERVAL:g} K) starting at T_pc - dT / 2,'
                     f' x_lo held at T_w = T_pc + St L / cp (St = {STEFAN_NUMBER:.7g}: lambda = {STEFAN_LAMBDA:g}), '
                     f'{round(STEFAN_DURATION / STEFAN_STEP)} steps of {STEFAN_STEP:g} s; builtin '
                     f'tetrahedra of {TETRAHEDRON_CELL * 1e6:g} um (one cube across). Neumann: s = 2 lambda sqrt(a t), '
                     'liquid (T - T_m) / (T_w - T_m) = 1 - erf(x / (2 sqrt(a t))) / erf(lambda). error = the largest '
                     f'probe deviation at x = {", ".join(f"{x * 1e3:g}" for x in STEFAN_PROBES)} mm (over T_w - T_m); '
                     f'tolerance {STEFAN_TOLERANCE:g} (implicit Euler, P1, the smoothed interval and the per-node '
                     'front).'),
        specs=lambda: {'tetrahedra': _stefan_tetrahedra()}, check=_check_stefan),
)
