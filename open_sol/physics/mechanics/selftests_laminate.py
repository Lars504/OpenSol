"""Self-tests of layered plates and shells and of the shell's large deflection (definition_shell registers them):
section stiffness of a homogeneous, a cross-ply and a sandwich stack against hand formulas; the bimetal strip formula
(Timoshenko 1925) for a heated two-layer sheet and its thin-film limit (Stoney), exact on any mesh because the curvature
is uniform; a piezoelectric unimorph cantilever; the Navier series of a cross-ply plate; a strip between immovable
hinges at a deflection of ~3 thicknesses against the exact cylindrical-bending solution of a long rectangular plate; the
modes of a film in tension; the Newton tangent against differences of the internal force. Cases with an exact discrete
solution have round-off tolerances; the mesh-dependent ones (Navier, strip, modes) are estimates for the meshes used."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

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


def _tension_specs():
    features = [FeatureSpec('edges', 'pinned', list(_FACES)),
                FeatureSpec('turn_x', 'constraint', ['x_lo', 'x_hi'], {'theta_x': True}),
                FeatureSpec('turn_y', 'constraint', ['y_lo', 'y_hi'], {'theta_y': True}),
                _layer('film', _FILM_THICKNESS, stress_1=_SHEET_STRESS), FeatureSpec('modes', 'resonance_table')]
    return {'tension': _spec('modes of a sheet in film tension', 'shell', features,
                             StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
                             (_FILM_SIDE, _FILM_SIDE), 16, {'prestressed_modes': True})}


def _check_tension(results_by_name):
    checks = SubChecks()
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
                     f'cells, prestressed_modes: omega^2 = (D k^4 + N k^2) / (rho h) ({_MODE_TOLERANCE:g}).'),
        specs=_tension_specs, check=_check_tension),
)
