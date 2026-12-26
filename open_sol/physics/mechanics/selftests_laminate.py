"""Self-tests of layered plates and shells and of the shell's large deflection (definition_shell registers them):
section stiffness of a homogeneous, a cross-ply and a sandwich stack against hand formulas; the bimetal strip formula
(Timoshenko 1925) for a heated two-layer sheet and its thin-film limit (Stoney), exact on any mesh because the
curvature is uniform; a piezoelectric unimorph cantilever; layered strips heated in time by a heat physics; the Navier
series of a cross-ply plate; a strip between immovable hinges at a deflection of ~3 thicknesses against the exact
cylindrical-bending solution of a long rectangular plate; the modes of a film in tension; the Newton tangent against
differences of the internal force. Cases with an exact discrete solution have round-off tolerances; the mesh-dependent
ones (Navier, strip, modes) are estimates for the meshes used."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_PHYSICS = 'structure'
_FACES = ['x_lo', 'x_hi', 'y_lo', 'y_hi']
_EXACT_TOLERANCE = 1e-6       # exact discrete solutions: float32 probes and the round-off of thin sheets
_SECTION_TOLERANCE = 1e-10


def _spec(title, type_name, features, study, size, cells, settings=None, thickness=0.01):
    """A sheet size (x, y) with cells (x, y) of the drawn 'base' material and a point 'tip' at the middle of x_hi."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec('tip', 'point', {'x': size[0], 'y': 0.5 * size[1]}),
                  GeometrySpec('centre', 'point', {'x': 0.5 * size[0], 'y': 0.5 * size[1]})],
        materials=[MaterialSpec('base', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON, 'rho': _RHO},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, type_name, settings={'thickness': thickness, **(settings or {})},
                             features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=size[0] / cells)],
        solver_defaults=cpu_defaults(), study=study)


_YOUNGS, _POISSON, _RHO = (float32_value(value) for value in (70e9, 0.3, 2700.0))


def _layer(name, thickness, **params):
    return FeatureSpec(name, 'layer', ['all'], {'thickness': thickness, **params})


def _value(results, feature):
    return float(np.asarray(results.result(_PHYSICS, feature)['values'], dtype=np.float64)[-1])


def bimetal_curvature(bottom, top, strain) -> float:
    """Curvature [1/m] of two bonded layers (thickness, Young's modulus) of one Poisson ratio when the top one's free
    strain exceeds the bottom one's by `strain` (positive: the top side longer); Timoshenko 1925."""
    m, n = bottom[0] / top[0], bottom[1] / top[1]
    height = bottom[0] + top[0]
    return 6.0 * strain * (1.0 + m) ** 2 / (height * (3.0 * (1.0 + m) ** 2 + (1.0 + m * n) * (m * m + 1.0 / (m * n))))


# ---- laminate_section: LaminateSection of one element, no run
def _section(layers, reference='middle'):
    from .laminate import Layer, LaminateSection, LayerStack
    stack = LayerStack(1, reference)
    for index, (thickness, elastic, angle) in enumerate(layers):
        stack.add(Layer(f'layer_{index}', np.ones(1, dtype=bool), thickness, elastic, 1.0, angle))
    zero = np.zeros(1)
    return LaminateSection(stack, np.zeros(1, dtype=np.int64), zero, zero, zero, 1.0, 1.0, 'self-test')


def _isotropic(e, nu):
    shear = e / (2.0 * (1.0 + nu))
    return (e, e, nu, shear, shear, shear)


def _check_section(results_by_name):
    checks = SubChecks()

    def compare(name, measured, expected, tolerance=_SECTION_TOLERANCE):
        measured, expected = np.asarray(measured, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        checks.add_error(name, float(np.max(np.abs(measured - expected)) / np.max(np.abs(expected))), tolerance)
    e, nu, h = 70e9, 0.3, 2e-3
    plane = e / (1.0 - nu ** 2) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])
    shear = 5.0 / 6.0 * e / (2.0 * (1.0 + nu)) * h * np.eye(2)
    for name, parts in (('one layer', (h,)), ('three equal layers', (0.2 * h, 0.5 * h, 0.3 * h))):
        section = _section([(part, _isotropic(e, nu), 0.3 * index) for index, part in enumerate(parts)])
        compare(f'{name}: A', section.membrane[0], plane * h)
        compare(f'{name}: D', section.bending[0], plane * h ** 3 / 12.0)
        compare(f'{name}: shear 5/6 G h', section.shear[0], shear)
    ply = (140e9, 10e9, 0.3, 5e9, 5e9, 3.5e9)
    stack = [(0.25 * h, ply, angle) for angle in (0.0, 0.5 * math.pi, 0.5 * math.pi, 0.0)]
    section = _section(stack)
    q11, q22 = (ply[index] / (1.0 - ply[2] ** 2 * ply[1] / ply[0]) for index in (0, 1))
    q12 = ply[2] * q22
    compare('cross-ply: A', section.membrane[0],
            h * np.array([[0.5 * (q11 + q22), q12, 0.0], [q12, 0.5 * (q11 + q22), 0.0], [0.0, 0.0, ply[3]]]))
    bending = h ** 3 / 12.0 * np.array([[(7.0 * q11 + q22) / 8.0, q12, 0.0], [q12, (q11 + 7.0 * q22) / 8.0, 0.0],
                                        [0.0, 0.0, ply[3]]])
    compare('cross-ply: D', section.bending[0], bending)
    checks.add_error('cross-ply: B = 0', float(np.abs(section.coupling).max() / (q11 * h ** 2)), _SECTION_TOLERANCE)
    shifted = _section(stack, 'bottom')
    compare('offset: D* unchanged', shifted.reduced[0], bending)
    compare('offset: shear unchanged', shifted.shear[0], section.shear[0])
    # sandwich: a core that carries the shear, H -> G_c d^2 / c, d the distance of the face middles (faces 1 / 50 c)
    core, face, soft = 1e-2, 2e-4, _isotropic(7e4, 0.3)
    sandwich = _section([(face, _isotropic(e, nu), 0.0), (core, soft, 0.0), (face, _isotropic(e, nu), 0.0)])
    compare('sandwich: shear G_c d^2 / c', sandwich.shear[0], soft[3] * (core + face) ** 2 / core * np.eye(2), 2e-3)
    return checks.result()


# ---- laminate_bimetal: a quarter of a free square sheet (two symmetry planes), heated two-layer stack and a stressed
# thin film; the curvature is uniform and equal along x and y (equal Poisson ratios), so the elements are exact
_QUARTER, _QUARTER_CELLS = 1.0, 4
_STRIP_BOTTOM, _STRIP_TOP = (6e-3, 200e9), (4e-3, 100e9)      # (thickness, Young's modulus)
_ALPHAS, _HEATING = (12e-6, 19e-6), 100.0
_FILM_BASE, _FILM, _FILM_STRESS = (1e-2, 170e9), (1e-5, 250e9), 1e8
_STONEY_TOLERANCE = 1e-2                                      # film / substrate thickness 1e-3: a few parts in 1000


def _bimetal_specs():
    def spec(title, layers, extra=()):
        features = [FeatureSpec('plane_x', 'symmetry', ['x_lo']), FeatureSpec('plane_y', 'symmetry', ['y_lo']),
                    FeatureSpec('hold', 'point_constraint', ['centre'], {'u_z': True}), *layers, *extra,
                    FeatureSpec('shape', 'bow', ['all']), FeatureSpec('faces', 'layer_stress', ['all'])]
        return _spec(title, 'shell', features, StudySpec(type=STATIONARY_STUDY), (_QUARTER, _QUARTER), _QUARTER_CELLS)

    def layer(name, data, **params):
        return _layer(name, data[0], constants='isotropic', E=data[1], nu=0.3, **params)
    return {'heated': spec('heated bimetal sheet', [layer('bottom', _STRIP_BOTTOM, alpha_1=_ALPHAS[0]),
                                                    layer('top', _STRIP_TOP, alpha_1=_ALPHAS[1])],
                           [FeatureSpec('warm', 'thermal_load', ['all'], {'temperature_change': _HEATING})]),
            'film': spec('film in tension on a thick sheet', [layer('base', _FILM_BASE),
                                                              layer('film', _FILM, stress_1=_FILM_STRESS)])}


def _check_bimetal(results_by_name):
    checks = SubChecks()
    film_strain = -_FILM_STRESS * (1.0 - 0.3) / _FILM[1]      # free strain of the released film
    expected = {'heated': -bimetal_curvature(_STRIP_BOTTOM, _STRIP_TOP, (_ALPHAS[1] - _ALPHAS[0]) * _HEATING),
                'film': -bimetal_curvature(_FILM_BASE, _FILM, film_strain)}      # w_,xx = -kappa
    thicknesses = {'heated': (_STRIP_BOTTOM[0], _STRIP_TOP[0]), 'film': (_FILM_BASE[0], _FILM[0])}
    for name, curvature in expected.items():
        shape = results_by_name[name].result(_PHYSICS, 'shape')
        checks.add_relative(f'{name}: curvature_xx', shape['curvature_xx'], curvature, _EXACT_TOLERANCE)
        checks.add_relative(f'{name}: curvature_yy', shape['curvature_yy'], curvature, _EXACT_TOLERANCE)
        checks.add_relative(f'{name}: bow', shape['bow'], -0.25 * curvature * _QUARTER ** 2, _EXACT_TOLERANCE)
        rows = results_by_name[name].result(_PHYSICS, 'faces')['rows']     # bottom, top of each layer
        forces = [0.5 * height * (float(rows[2 * index][2]) + float(rows[2 * index + 1][2]))
                  for index, height in enumerate(thicknesses[name])]
        checks.add_error(f'{name}: no net force', abs(sum(forces)) / abs(forces[1]), _EXACT_TOLERANCE, forces=forces)
    stoney = 6.0 * _FILM_STRESS * _FILM[0] * (1.0 - 0.3) / (_FILM_BASE[1] * _FILM_BASE[0] ** 2)
    checks.add_relative('film: Stoney', results_by_name['film'].result(_PHYSICS, 'shape')['curvature_xx'], stoney,
                        _STONEY_TOLERANCE)
    return checks.result()


# ---- laminate_piezo_unimorph: a wide cantilever plate (no curvature across: symmetry on the y faces) with a
# piezoelectric film. Without curvature across, the moment balance along x gives (1 + nu) x the free bimetal curvature
_LENGTH, _WIDTH, _UNIMORPH_CELLS = 1.0, 0.25, 8
_BASE, _ACTIVE = (5e-3, 170e9), (2e-3, 80e9)
_E31_F, _VOLTAGE = -10.0, 100.0
_OPEN_TOLERANCE = 1e-9


def _unimorph_specs():
    features = [FeatureSpec('root', 'clamped', ['x_lo']), FeatureSpec('sides', 'symmetry', ['y_lo', 'y_hi']),
                _layer('base', _BASE[0], constants='isotropic', E=_BASE[1], nu=0.3),
                _layer('active', _ACTIVE[0], constants='isotropic', E=_ACTIVE[1], nu=0.3, piezoelectric='e31_f',
                       e_31f=_E31_F, voltage=_VOLTAGE, relative_permittivity=1000.0),
                FeatureSpec('w_tip', 'plate_probe', ['tip'], {'component': 'w'}),
                FeatureSpec('electrode', 'layer_charge', [], {'layer': 'active'})]
    return {'unimorph': _spec('piezoelectric unimorph cantilever', 'plate', features, StudySpec(type=STATIONARY_STUDY),
                              (_LENGTH, _WIDTH), _UNIMORPH_CELLS)}


def _check_unimorph(results_by_name):
    checks = SubChecks()
    results = results_by_name['unimorph']
    free_strain = _E31_F * (1.0 - 0.3) / _ACTIVE[1] * (-_VOLTAGE / _ACTIVE[0])      # d31 E_3
    expected = -0.5 * 1.3 * bimetal_curvature(_BASE, _ACTIVE, free_strain) * _LENGTH ** 2
    checks.add_relative('tip deflection', _value(results, 'w_tip'), expected, _EXACT_TOLERANCE)
    electrode = results.result(_PHYSICS, 'electrode')
    checks.add_error('no charge at the open-circuit voltage without a load',
                     abs(float(electrode['open_circuit_voltage'])) / _VOLTAGE, _OPEN_TOLERANCE)
    checks.add_bound('free capacitance above the blocked one', float(electrode['capacitance'])
                     / float(electrode['capacitance_blocked']), 1.0, at_least=True)
    return checks.result()


# ---- laminate_heat_in_time: an insulated strip at T0 + 20 K heated by 10 K per step. A step takes the temperature at
# its start: 20, 30, 40, 50 K; a quasi_static run ends on the final 60 K, the newmark ones ('ringing') keep their last
# step.
# Cantilevers of two equal halves with expansions -a, +a and no curvature across (faces y: symmetry): curvature
# (1 + nu) x the free bimetal's, the middle surface keeps its length, so with large deflection the strip is an arc.
# Between clamps nothing moves: support force E h a dT / (1 - nu) per width (both halves +a), moment -E a dT h^2 /
# (4 (1 - nu)) (halves -a, +a).
_START_K, _STEP_K, _STEPS, _TIME_STEP = 20.0, 10.0, 4, 0.1
_HEAT_SIZE, _HEAT_CELLS, _HALF, _HEAT_ALPHA = (0.2, 0.05), 4, (5e-3, 100e9), 2e-6
_HEAT_CAPACITY, _HEAT_COUPLING = 1e6, 'heat_layered_thermal_strain'   # J/(m^3 K); definition_laminate.HEAT_LAYERED_NAME
_HEAT_TOLERANCE = 2e-5            # float32 temperatures near 300 K against 20 K
_FILM_GAP, _FILM_VISCOSITY = 5e-3, 1e-2
_FILM_LOAD_TOLERANCE = 1e-2       # the pressure of the film moves the tip by some 1e-3
_FILM_VOLUME_TOLERANCE = 1e-4     # float32 samples of the volume, which changes by some percent


def _heat_in_time_specs():
    def halves(bottom, **top):
        half = {'constants': 'isotropic', 'E': _HALF[1], 'nu': 0.3, 'rho': 2700.0}
        return [_layer('lower', _HALF[0], alpha_1=bottom * _HEAT_ALPHA, **half),
                _layer('upper', _HALF[0], alpha_1=_HEAT_ALPHA, **half, **top)]

    def structure(name, type_name, held, layers, records, scheme='quasi_static', **settings):
        clamp = 'clamped' if type_name == 'plate' else 'fixed'
        return PhysicsSpec(name, type_name, settings={'time_integration': scheme, 'time_step': _TIME_STEP, **settings},
                           features=[*(FeatureSpec(face, clamp, [face]) for face in held),
                                     FeatureSpec('sides', 'symmetry', ['y_lo', 'y_hi']), *layers, *records])

    ends = ('x_lo', 'x_hi')
    tip = FeatureSpec('tip', 'plate_probe', ['tip'], {'component': 'w'})
    structures = [
        structure('plate', 'plate', ends[:1], halves(-1.0, piezoelectric='e31_f', e_31f=_E31_F), [
            tip, FeatureSpec('energy', 'energy_monitor', params={'quantity': 'strain_energy'}),
            FeatureSpec('electrode', 'layer_charge', [], {'layer': 'upper'})]),
        structure('plate_ringing', 'plate', ends, halves(-1.0), [
            FeatureSpec('moment', 'plate_probe', ['centre'], {'component': 'moment_xx'})], 'newmark'),
        structure('filmed', 'plate', ends[:1], halves(-1.0), [
            tip, FeatureSpec('film', 'fluid_film', ['all'], {'gap': _FILM_GAP, 'viscosity': _FILM_VISCOSITY,
                                                             'density': 1.0}),
            FeatureSpec('port', 'film_port', ['x_hi'], {'pressure': 0.0}),
            FeatureSpec('volume', 'film_monitor', params={'quantity': 'film_volume'}),
            FeatureSpec('flow', 'film_monitor', params={'quantity': 'port_flow', 'port': 'port'})]),
        structure('shell', 'shell', ends, halves(1.0), []),
        structure('shell_ringing', 'shell', ends, halves(1.0), [], 'newmark'),
        structure('bent', 'shell', ends[:1], halves(-1.0), [
            FeatureSpec('tip', 'shell_probe', ['tip'], {'component': 'u_z'})], large_deflection=True),
        structure('column', 'shell', ends, halves(1.0), [], large_deflection=True)]
    heat = PhysicsSpec('heat', 'heat', settings={'T0': 300.0, 'time_mode': 'transient', 'time_step': _TIME_STEP},
                       features=[
        FeatureSpec('start', 'initial_temperature', ['all'], {'temperature': 300.0 + _START_K}),
        FeatureSpec('source', 'heat_source', ['all'], {'Q': _HEAT_CAPACITY * _STEP_K / _TIME_STEP})])
    spec = _spec('layered strips heated in time', 'plate', (), StudySpec(
        type=TIME_DEPENDENT_STUDY, settings={'duration': _STEPS * _TIME_STEP}), _HEAT_SIZE, _HEAT_CELLS)
    spec.materials[0].properties.update(k=40.0, cp=_HEAT_CAPACITY / _RHO)
    spec.physics = [heat, *structures]
    spec.couplings = [CouplingSpec(f'warm_{physics.name}', _HEAT_COUPLING, 'heat', physics.name)
                      for physics in structures]
    return {'heated': spec}


def _check_heat_in_time(results_by_name):
    checks = SubChecks()
    results = results_by_name['heated']
    solvers = results.session.physics
    length, width = _HEAT_SIZE
    lagging = _START_K + _STEP_K * np.arange(_STEPS)
    final = np.array([*lagging[:-1], _START_K + _STEP_K * _STEPS])

    def series(physics, feature):
        return np.asarray(results.result(physics, feature)['values'], dtype=np.float64)

    def compare(name, measured, expected, tolerance):
        same = measured.shape == expected.shape
        checks.add_error(name, np.max(np.abs(measured / expected - 1.0)) if same else math.inf, tolerance,
                         value=measured.tolist(), expected=expected.tolist())

    curvature = 1.3 * bimetal_curvature(_HALF, _HALF, 2.0 * _HEAT_ALPHA) * final   # |w_,xx|, the hotter growth on top
    held = _HALF[1] * _HEAT_ALPHA / (1.0 - 0.3)                                    # stress per kelvin
    compare('plate: tip', series('plate', 'tip'), -0.5 * curvature * length ** 2, _HEAT_TOLERANCE)
    energy = series('plate', 'energy')
    compare('plate: strain energy in time', energy / energy[0], (final / final[0]) ** 2, _HEAT_TOLERANCE)
    # D3 = e (eps_x + eps_y - 2 alpha dT) at the middle of the upper half, eps_y = 0
    strain = curvature[-1] * 0.5 * _HALF[0] - 2.0 * _HEAT_ALPHA * final[-1]
    checks.add_relative('plate: charge', results.result('plate', 'electrode')['charge'],
                        -_E31_F * strain * length * width, _HEAT_TOLERANCE)
    compare('newmark plate: moment', series('plate_ringing', 'moment'), -held * _HALF[0] ** 2 * lagging,
            _HEAT_TOLERANCE)
    compare('plate on a film: tip', series('filmed', 'tip'), -0.5 * curvature * length ** 2, _FILM_LOAD_TOLERANCE)
    volume, flow = series('filmed', 'volume'), series('filmed', 'flow')
    checks.add_relative('film: flow of the last step', flow[-1] * _TIME_STEP, volume[-1] - volume[-2],
                        _FILM_VOLUME_TOLERANCE, samples=len(flow))
    checks.add_relative('film: volume let in', results.result('filmed', 'port')['inflow_volume'],
                        volume[-1] - _FILM_GAP * length * width, _FILM_VOLUME_TOLERANCE)
    compare('large deflection: tip', series('bent', 'tip'), -(1.0 - np.cos(curvature * length)) / curvature,
            _HEAT_TOLERANCE)
    for name, rise in (('shell', final), ('column', final), ('shell_ringing', lagging)):
        checks.add_relative(f'{name}: support force', results.result(name, 'x_lo')['F_x'],
                            held * 2.0 * _HALF[0] * width * rise[-1], _HEAT_TOLERANCE)
    for name in ('plate_ringing', 'shell_ringing'):
        checks.add(f'{name}: no static solve', solvers[name].n_static_solves == 0, value=solvers[name].n_static_solves)
    # a last temperature far beyond buckling is refused as in a step
    column = solvers['column']
    column.inject_source('temperature_rise', np.full(column.domain.n_elements, 1e4))
    checks.add_raises('column: buckled by the last temperature', column.solve_final_temperature)
    return checks.result()


# ---- laminate_cross_ply_navier: thin simply supported square plate, plies 0 / 90 / 90 / 0, uniform pressure
_PLY = {'E_1': 100e9, 'E_2': 20e9, 'nu_12': 0.25, 'G_12': 8e9, 'G_13': 8e9, 'G_23': 6e9}
_PLY_THICKNESS, _PRESSURE = 2.5e-3, 1e3
_NAVIER_TOLERANCE = 3e-2


def _navier_specs():
    plies = [_layer(f'ply_{index}', _PLY_THICKNESS, constants='orthotropic', angle=angle, **_PLY)
             for index, angle in enumerate((0.0, 90.0, 90.0, 0.0))]
    features = [FeatureSpec('edges', 'simply_supported', list(_FACES)), *plies,
                FeatureSpec('load', 'pressure', ['all'], {'pressure': _PRESSURE}),
                FeatureSpec('w_centre', 'plate_probe', ['centre'], {'component': 'w'})]
    return {'cross_ply': _spec('simply supported cross-ply plate', 'plate', features, StudySpec(type=STATIONARY_STUDY),
                               (1.0, 1.0), 16)}


def _navier_centre() -> float:
    """Kirchhoff centre deflection: sum over odd m, n of 16 q / (pi^2 m n) sin(m pi / 2) sin(n pi / 2) / (pi^4 [D11 m^4
    + 2 (D12 + 2 D66) m^2 n^2 + D22 n^4]), a = 1 m."""
    determinant = 1.0 - _PLY['nu_12'] ** 2 * _PLY['E_2'] / _PLY['E_1']
    q11, q22 = _PLY['E_1'] / determinant, _PLY['E_2'] / determinant
    cube = (4.0 * _PLY_THICKNESS) ** 3 / 12.0
    d11, d22 = cube * (7.0 * q11 + q22) / 8.0, cube * (q11 + 7.0 * q22) / 8.0
    d12, d66 = cube * _PLY['nu_12'] * q22, cube * _PLY['G_12']
    odd = np.arange(1, 200, 2, dtype=np.float64)
    m, n = np.meshgrid(odd, odd, indexing='ij')
    stiffness = math.pi ** 4 * (d11 * m ** 4 + 2.0 * (d12 + 2.0 * d66) * m ** 2 * n ** 2 + d22 * n ** 4)
    signs = np.sin(0.5 * m * math.pi) * np.sin(0.5 * n * math.pi)
    return float(np.sum(16.0 * _PRESSURE / (math.pi ** 2 * m * n) * signs / stiffness))


def _check_navier(results_by_name):
    checks = SubChecks()
    checks.add_relative('centre deflection', _value(results_by_name['cross_ply'], 'w_centre'), _navier_centre(),
                        _NAVIER_TOLERANCE)
    return checks.result()


# ---- shell_large_deflection_strip: half of a strip of span 1 m between immovable hinges, no strain across (symmetry on
# the y faces), uniform pressure: D w'''' - S w'' = q with the tension S from the stretching, S (1 - nu^2) / (E h) =
# mean of w'^2 / 2 (Timoshenko, long rectangular plate bent to a cylindrical surface; dead pressure)
_SPAN, _STRIP_THICKNESS, _STRIP_PRESSURE, _STRIP_CELLS = 1.0, 0.01, 4e5, 24
_STRIP_TOLERANCE = 2e-2


def _strip_specs():
    features = [FeatureSpec('hinge', 'pinned', ['x_lo']), FeatureSpec('middle', 'symmetry', ['x_hi']),
                FeatureSpec('sides', 'symmetry', ['y_lo', 'y_hi']),
                FeatureSpec('load', 'pressure', ['all'], {'pressure': _STRIP_PRESSURE}),
                FeatureSpec('w_middle', 'shell_probe', ['tip'], {'component': 'u_z'}),
                FeatureSpec('tension', 'shell_probe', ['tip'], {'component': 'membrane_11'})]
    return {'strip': _spec('strip between immovable hinges, large deflection', 'shell', features,
                           StudySpec(type=STATIONARY_STUDY), (0.5 * _SPAN, _SPAN / _STRIP_CELLS), _STRIP_CELLS,
                           {'large_deflection': True, 'load_steps': 2}, _STRIP_THICKNESS)}


def cylindrical_bending() -> tuple:
    """(middle deflection [m], tension S [N/m]) of the strip."""
    extensional = _YOUNGS * _STRIP_THICKNESS / (1.0 - _POISSON ** 2)
    bending = extensional * _STRIP_THICKNESS ** 2 / 12.0
    nodes, weights = np.polynomial.legendre.leggauss(200)
    x = 0.25 * _SPAN * (nodes + 1.0)          # from the middle to the hinge

    def excess(tension):
        k = math.sqrt(tension / bending)
        end = 0.5 * k * _SPAN
        rise = (np.exp(k * x - end) - np.exp(-k * x - end)) / (1.0 + math.exp(-2.0 * end))   # sinh(k x) / cosh(end)
        slope = _STRIP_PRESSURE / tension * (rise / k - x)
        return float(0.5 * weights @ (0.5 * slope ** 2)) - tension / extensional
    low, high = 1e-6 * extensional, 1e-1 * extensional
    for _ in range(200):
        middle = math.sqrt(low * high)
        low, high = (middle, high) if excess(middle) > 0.0 else (low, middle)
    u = 0.5 * _SPAN * math.sqrt(low / bending)
    deflection = _STRIP_PRESSURE * _SPAN ** 4 / (16.0 * u ** 4 * bending) * (1.0 / math.cosh(u) - 1.0 + 0.5 * u * u)
    return deflection, low


def _check_strip(results_by_name):
    checks = SubChecks()
    deflection, tension = cylindrical_bending()
    results = results_by_name['strip']
    checks.add_relative('middle deflection', _value(results, 'w_middle'), deflection, _STRIP_TOLERANCE)
    checks.add_relative('tension', _value(results, 'tension'), tension, _STRIP_TOLERANCE)
    return checks.result(deflection_over_thickness=deflection / _STRIP_THICKNESS)


# ---- shell_large_deflection_tangent: two random facets in one plane. The internal force is a cubic polynomial of the
# displacement, so the five-point difference is exact; a large rigid rotation has no strain
def _check_tangent(results_by_name):
    from .plate import triangle_gradients
    from .shell_large_deflection import LargeDeflection, ShellElements
    random = np.random.default_rng(7)
    nodes = np.array([[0.0, 0.0], [1.1, 0.1], [1.0, 0.9], [-0.1, 1.2]])
    owners = np.array([[0, 1, 2], [0, 2, 3]])
    area, gradients = triangle_gradients(nodes[owners], 'self-test')
    frame, _ = np.linalg.qr(random.normal(size=(3, 3)))
    membrane, bending = np.zeros((2, 3, 18)), np.zeros((2, 3, 18))
    membrane[:, 0, 0::6] = membrane[:, 2, 1::6] = gradients[..., 0]
    membrane[:, 1, 1::6] = membrane[:, 2, 0::6] = gradients[..., 1]
    for component in (3, 4, 5):
        bending[:, :, component::6] = random.normal(size=(2, 3, 3))
    root, rest = random.normal(size=(2, 6, 6)), random.normal(size=(2, 18, 18))
    elements = ShellElements(area, gradients, np.tile(frame, (2, 1, 1)), membrane, bending,
                             root @ np.swapaxes(root, 1, 2), rest + np.swapaxes(rest, 1, 2), owners)
    solver = LargeDeflection('self-test', elements, np.ones(24), np.ones(24, dtype=bool))
    state, direction, initial = random.normal(size=24), random.normal(size=24), random.normal(size=(2, 6))

    def force(step):
        return solver.internal_forces(state + step * direction, initial)
    difference = (8.0 * (force(1.0) - force(-1.0)) - (force(2.0) - force(-2.0))) / 12.0
    tangent = solver.tangent(state, initial)
    checks = SubChecks()
    checks.add_error('tangent', float(np.linalg.norm(tangent @ direction - difference) / np.linalg.norm(difference)),
                     1e-10)
    checks.add_error('symmetry', float(abs(tangent - tangent.T).max() / abs(tangent).max()), 1e-12)
    turn, _ = np.linalg.qr(random.normal(size=(3, 3)))
    turn *= np.sign(np.linalg.det(turn))
    rotated = np.zeros((4, 6))
    positions = nodes @ frame[:2]
    rotated[:, :3] = positions @ turn.T - positions
    checks.add_error('rigid rotation without strain', float(np.abs(solver.strains(rotated.ravel())).max()), 1e-12)
    return checks.result()


# ---- shell_film_tension_modes: square sheet of one layer with film stress, all edges held: N = stress h everywhere, so
# omega_11^2 = (D k^4 + N k^2) / (rho h), k^2 = 2 pi^2 / a^2; the stress makes N k^2 = 3 D k^4 (twice the frequency)
_FILM_SIDE, _FILM_THICKNESS = 1.0, 0.01
_WAVE_SQUARED = 2.0 * math.pi ** 2 / _FILM_SIDE ** 2
_SHEET_STRESS = 3.0 * _YOUNGS * _FILM_THICKNESS ** 2 / (12.0 * (1.0 - _POISSON ** 2)) * _WAVE_SQUARED
_MODE_TOLERANCE = 3e-2
_DRAWN_TOLERANCE = 1e-9       # mode_shapes: volume and mass inside the drawn surface


def _tension_specs():
    features = [FeatureSpec('edges', 'pinned', list(_FACES)),
                FeatureSpec('turn_x', 'constraint', ['x_lo', 'x_hi'], {'theta_x': True}),
                FeatureSpec('turn_y', 'constraint', ['y_lo', 'y_hi'], {'theta_y': True}),
                _layer('film', _FILM_THICKNESS, stress_1=_SHEET_STRESS), FeatureSpec('modes', 'resonance_table')]
    return {'tension': _spec('modes of a sheet in film tension', 'shell', features,
                             StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
                             (_FILM_SIDE, _FILM_SIDE), 16, {'prestressed_modes': True})}


def _drawn_body(type_name, support) -> tuple:
    """(ModeSurface, no solve) of a strip 1 x 0.5 that exists only through its layers, on their underside: silicon
    everywhere, metal on the half x < 0.5."""
    from ...model.builder import build
    spec = _spec('drawn body', type_name, [
        FeatureSpec('root', support, ['x_lo']),
        _layer('silicon', 0.004, constants='isotropic', E=160e9, nu=0.3, rho=2000.0),
        FeatureSpec('metal', 'layer', ['left'], {'thickness': 0.002, 'constants': 'isotropic', 'E': 200e9, 'nu': 0.3,
                                                 'rho': 8000.0})],
        StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}), (1.0, 0.5), 4,
        {'stack_reference': 'bottom'}, thickness=0.05)
    spec.geometry.append(GeometrySpec('left', 'rectangle', {'x0': 0.0, 'x1': 0.5, 'y0': 0.0, 'y1': 0.5}))
    spec.materials = [MaterialSpec('drawing', properties={'rho': 1.0}, selection=['all'])]
    session = build(spec, log=lambda level, message: None)
    try:
        return session.sim.physics[_PHYSICS].mode_surface()
    finally:
        session.close()


def _check_drawn_bodies(checks):
    for type_name, support in (('plate', 'clamped'), ('shell', 'fixed')):
        body = _drawn_body(type_name, support)
        corners = body.nodes[body.triangles]
        parts = np.einsum('ij,ij->i', corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6.0
        mass = float(parts @ body.density[body.triangles].mean(axis=1))
        checks.add_relative(f'{type_name}: drawn volume', float(parts.sum()), 0.25 * (2 * 0.004 + 0.002),
                            _DRAWN_TOLERANCE)
        checks.add_relative(f'{type_name}: drawn mass', mass, 0.25 * (2 * 8.0 + 16.0), _DRAWN_TOLERANCE)
        checks.add_error(f'{type_name}: on its underside', abs(float(body.nodes[:, 2].min())), 0.0)


def _check_tension(results_by_name):
    checks = SubChecks()
    _check_drawn_bodies(checks)
    bending = _YOUNGS * _FILM_THICKNESS ** 3 / (12.0 * (1.0 - _POISSON ** 2))
    expected = math.sqrt(4.0 * bending * _WAVE_SQUARED ** 2 / (_RHO * _FILM_THICKNESS)) / (2.0 * math.pi)
    rows = results_by_name['tension'].result(_PHYSICS, 'modes')['rows']
    checks.add_relative('first frequency', rows[0][1], expected, _MODE_TOLERANCE)
    return checks.result()


LAMINATE_CASES = (
    SelfTestCase(
        name='laminate_section',
        label='Layered section: stiffness of homogeneous, cross-ply and sandwich stacks',
        description=('A, B, D and the transverse shear stiffness of LaminateSection: one material in one or three '
                     'layers (E h, E h^3 / 12, 5/6 G h), plies 0 / 90 / 90 / 0 (hand formula, B = 0, bending stiffness '
                     f'independent of the reference height; {_SECTION_TOLERANCE:g}) and a sandwich with a soft core '
                     '(G_c d^2 / c within 2e-3: the faces are 1/50 of the core).'),
        specs=no_runs, check=_check_section),
    SelfTestCase(
        name='laminate_bimetal',
        label='Layered shell: heated bimetal and stressed film (Timoshenko, Stoney)',
        description=('Quarter of a free square two-layer sheet, 4 x 4 cells: curvature and bow under a temperature '
                     f'change and under a film stress against the bimetal formula ({_EXACT_TOLERANCE:g}: the uniform '
                     'curvature is exact on any mesh), zero net force of the layer stresses, and the thin-film formula '
                     f'of Stoney ({_STONEY_TOLERANCE:g} at a thickness ratio of 1e-3).'),
        specs=_bimetal_specs, check=_check_bimetal),
    SelfTestCase(
        name='laminate_piezo_unimorph',
        label='Layered plate: piezoelectric unimorph cantilever',
        description=('Wide cantilever of a passive and a piezoelectric layer under a voltage: tip deflection (1 + nu) '
                     f'x bimetal curvature x L^2 / 2 ({_EXACT_TOLERANCE:g}, exact on any mesh); without another load '
                     f'the open-circuit voltage is 0 ({_OPEN_TOLERANCE:g}) and the free capacitance exceeds the '
                     'blocked one.'),
        specs=_unimorph_specs, check=_check_unimorph),
    SelfTestCase(
        name='laminate_heat_in_time',
        label='Layered plate and shell heated in time by a heat physics',
        description=('heat_layered_thermal_strain on two-layer strips of 4 cells under a heating ramp: the initial '
                     'temperature in the first step, the final one in every record of a quasi_static run (tip against '
                     'the bimetal formula, with large deflection against an arc, strain energy, electrode charge, '
                     f'support force between clamps; {_HEAT_TOLERANCE:g}), no extra solve after a newmark run, a '
                     'plate on a fluid film whose last step is taken once, a buckled last state refused. error = '
                     'number of failed sub-checks, tolerance 0.'),
        specs=_heat_in_time_specs, check=_check_heat_in_time),
    SelfTestCase(
        name='laminate_cross_ply_navier',
        label='Layered plate: simply supported cross-ply plate under pressure (Navier)',
        description=('Square plate of plies 0 / 90 / 90 / 0 (a / h = 100) on 16 x 16 cells: centre deflection against '
                     f'the Navier series of the orthotropic Kirchhoff plate ({_NAVIER_TOLERANCE:g}).'),
        specs=_navier_specs, check=_check_navier),
    SelfTestCase(
        name='shell_large_deflection_strip',
        label='Shell: strip between immovable hinges at large deflection (cylindrical bending)',
        description=('Half a strip under a uniform pressure that deflects by about three times its thickness, 24 '
                     'cells: middle deflection and tension against the exact solution of a long rectangular plate '
                     f'bent to a cylindrical surface ({_STRIP_TOLERANCE:g}).'),
        specs=_strip_specs, check=_check_strip),
    SelfTestCase(
        name='shell_large_deflection_tangent',
        label='Shell: large-deflection tangent stiffness and rigid rotation',
        description=('Two random facets: tangent stiffness against the five-point difference of the internal force '
                     '(exact for its cubic polynomial, 1e-10), its symmetry, and no strain in a large rigid rotation.'),
        specs=no_runs, check=_check_tangent),
    SelfTestCase(
        name='shell_film_tension_modes',
        label='Shell: vibration of a sheet in film tension',
        description=('Square sheet held at its edges with a film stress that doubles the first frequency, 16 x 16 '
                     f'cells, prestressed_modes: omega^2 = (D k^4 + N k^2) / (rho h) ({_MODE_TOLERANCE:g}). The body '
                     'that mode_shapes draws of a plate and a shell with a second layer on one half: its volume and mass '
                     f'({_DRAWN_TOLERANCE:g}).'),
        specs=_tension_specs, check=_check_tension),
)
