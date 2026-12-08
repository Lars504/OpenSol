"""Self-tests of phase_change on element meshes (linear triangles, planar and axisymmetric, and builtin tetrahedra): the
per-node lumped enthalpy of FEMHeatPhysics / FEMHeatPhysics3D. heat_phase_change_fem_box: an insulated box heated
uniformly, H(T_end) = H(T0) + Q t / rho exactly at every node (the lumped capacity and the consistent load share the
row sums of the P1 mass); heat_phase_change_fem_stefan: one-phase Neumann melting from a held wall against the
similarity solution. Registered by definition.register."""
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
BOX_TOLERANCE = 5e-5               # of the rise (fractions absolute): exact up to float32 T and Newton to 1e-6 dT

# ---- heat_phase_change_fem_stefan: a bar along x, x_lo held at WALL_T, the rest insulated ----
STEFAN_LAMBDA = 0.5                # similarity constant: front s = 2 lambda sqrt(a t)
STEFAN_NUMBER = math.sqrt(math.pi) * STEFAN_LAMBDA * math.exp(STEFAN_LAMBDA ** 2) * math.erf(STEFAN_LAMBDA)  # 0.5923
STEFAN_INTERVAL = 0.5              # K, dT: the solid starts at T_pc - dT / 2 (liquid fraction 0)
WALL_T = MELT_T + STEFAN_NUMBER * LATENT / CAPACITY   # ~359.2 K
STEFAN_START_T = MELT_T - 0.5 * STEFAN_INTERVAL
DIFFUSIVITY = CONDUCTIVITY / (DENSITY * CAPACITY)     # 2e-6 m^2/s
STEFAN_DURATION = 0.5              # s: the front at 2 lambda sqrt(a t) = 1 mm
STEFAN_STEP = 0.005                # s (100 steps)
STEFAN_LENGTH = 2e-3               # m: twice the final front
TRIANGLE_ELEMENT = 25e-6           # m: 40 elements across the melt
TETRAHEDRON_CELL = 50e-6           # m: builtin Kuhn cubes, one across the bar (20 across the melt)
STEFAN_PROBES = (0.2e-3, 0.4e-3, 0.6e-3)   # m: liquid probes at t_end
# implicit Euler (first order in dt), P1 at h = s / 40 (s / 20 on tetrahedra), the smoothed interval (dT / dT_wall
# ~ 1 %) and the staircase of the per-node front: ~1 % expected
STEFAN_TOLERANCE = 0.03            # probes over T_w - T_m; front relative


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


def _box_runs():
    return {'triangles': _box_triangles(None), 'axisymmetric': _box_triangles('axisymmetric'),
            'tetrahedra': _box_tetrahedra()}


def _last(results, feature) -> float:
    values = np.asarray(results.result(PHYSICS_NAME, feature)['values'], dtype=np.float64)
    return float(values[-1]) if values.size else math.nan


def _check_box(results_by_name):
    """Triangles: T_mean and the mean phase_indicator, tetrahedra: both probes (and alpha of their T) against the exact
    enthalpy inversion; error = the largest |T - T_exact| / (T_exact - T0) or fraction deviation."""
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


def _stefan_triangles():
    height = 2.0 * TRIANGLE_ELEMENT
    return ModelSpec(
        title='Self-test: one-phase Stefan melting on linear triangles',
        domain=DomainSpec(size_x=STEFAN_LENGTH, size_y=height), materials=[_stefan_material()],
        geometry=[GeometrySpec(f'probe_{index}_point', 'point', {'x': x, 'y': 0.5 * height})
                  for index, x in enumerate(STEFAN_PROBES)],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings=_stefan_settings(), features=_stefan_features())],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=TRIANGLE_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': STEFAN_DURATION}),
        derived_values=[DerivedValueSpec('fraction_mean', 'phase_indicator', [], 'mean')])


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


def _stefan_runs():
    return {'triangles': _stefan_triangles(), 'tetrahedra': _stefan_tetrahedra()}


def _stefan_theta(x) -> float:
    """(T - T_m) / (T_w - T_m) of Neumann's liquid at x, t_end (0 beyond the front)."""
    scale = 2.0 * math.sqrt(DIFFUSIVITY * STEFAN_DURATION)
    return max(0.0, 1.0 - math.erf(x / scale) / math.erf(STEFAN_LAMBDA))


def _check_stefan(results_by_name):
    """The liquid probes of both runs as (T - T_m) / (T_w - T_m) against the erf profile, and on triangles the melt
    depth = mean phase_indicator x the bar length against s = 2 lambda sqrt(a t_end); error = the largest probe
    deviation or relative front deviation."""
    errors, measured = {}, {}
    rise = WALL_T - MELT_T
    for run, results in results_by_name.items():
        for index, x in enumerate(STEFAN_PROBES):
            theta = (_last(results, f'probe_{index}') - MELT_T) / rise
            measured[f'{run}_probe_{index}'] = {'theta': theta, 'expected': _stefan_theta(x)}
            errors[f'{run}_probe_{index}'] = abs(theta - _stefan_theta(x))
    front = 2.0 * STEFAN_LAMBDA * math.sqrt(DIFFUSIVITY * STEFAN_DURATION)
    depth = float(results_by_name['triangles'].summary()['derived']['fraction_mean']) * STEFAN_LENGTH
    measured['triangles_front_m'] = {'depth': depth, 'expected': front}
    errors['triangles_front'] = abs(depth - front) / front
    error = max(errors.values()) if all(math.isfinite(value) for value in errors.values()) else math.inf
    return {'measured': depth, 'expected': front, 'error': error, 'tolerance': STEFAN_TOLERANCE,
            'details': {'errors': errors, 'measured': measured, 'stefan_number': STEFAN_NUMBER, 'wall_T': WALL_T}}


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
                     'node probes (tetrahedra). error = the largest deviation over the rise (fractions absolute); '
                     f'tolerance {BOX_TOLERANCE:g}.'),
        specs=_box_runs, check=_check_box),
    SelfTestCase(
        name='heat_phase_change_fem_stefan', label='Heat FEM: one-phase Stefan melting on triangles and tetrahedra',
        description=('Transient heat with phase_change on linear elements (cpu): a solid bar '
                     f'{STEFAN_LENGTH * 1e3:g} mm long (k = {CONDUCTIVITY:g}, rho = {DENSITY:g}, cp = {CAPACITY:g}, '
                     f'L = {LATENT:g} J/kg, T_pc = {MELT_T:g} K, dT = {STEFAN_INTERVAL:g} K) starting at T_pc - dT / 2,'
                     f' x_lo held at T_w = T_pc + St L / cp (St = {STEFAN_NUMBER:.7g}: lambda = {STEFAN_LAMBDA:g}), '
                     f'{round(STEFAN_DURATION / STEFAN_STEP)} steps of {STEFAN_STEP:g} s; triangles of '
                     f'{TRIANGLE_ELEMENT * 1e6:g} um (2 across), builtin tetrahedra of {TETRAHEDRON_CELL * 1e6:g} um '
                     '(one cube across). Neumann: s = 2 lambda sqrt(a t), liquid (T - T_m) / (T_w - T_m) = 1 - '
                     'erf(x / (2 sqrt(a t))) / erf(lambda). error = the largest of the probe deviations at x = '
                     f'{", ".join(f"{x * 1e3:g}" for x in STEFAN_PROBES)} mm (over T_w - T_m) and the relative error '
                     'of the triangle melt depth (mean phase_indicator x length); tolerance '
                     f'{STEFAN_TOLERANCE:g} (implicit Euler, P1, the smoothed interval and the per-node front).'),
        specs=_stefan_runs, check=_check_stefan),
)
