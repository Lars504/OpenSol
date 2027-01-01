"""Self-tests of spring supports, thin elastic layers and cohesive interfaces (definition.py registers them): two blocks
on springs with an elastic layer between them under uniform tension, shear and heating in the four element-mesh solids,
a column on springs and dampers (modes, frequency response), and the traction-separation curve and dissipated energy of
a cohesive interface between nearly rigid blocks in opening, shear, mixed mode and an unloading cycle, with the
consistent tangent against differences."""
import cmath
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             SelfTestCase)
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS = 'structure'
_SIDE = 1e-3                                   # edge of the blocks [m]: width, depth (3D), height of each
_CELL = 0.5e-3


def _stack_model(title, type_name, settings, features, properties, study, geometry=(), cell=_CELL):
    """Blocks 'lower' and 'upper' (_SIDE each) touching at mid height (y in 2D, z in 3D), builtin P1 / P2 mesh, cpu."""
    three_d = type_name.endswith('_3d')

    def block(name, low, high):
        bounds = {'x0': 0.0, 'x1': _SIDE, 'y0': 0.0 if three_d else low, 'y1': _SIDE if three_d else high}
        if three_d:
            bounds.update(z0=low, z1=high)
        return GeometrySpec(name, 'box' if three_d else 'rectangle', bounds)

    size = ({'size_x': _SIDE, 'size_y': _SIDE, 'size_z': 2.0 * _SIDE} if three_d else
            {'size_x': _SIDE, 'size_y': 2.0 * _SIDE})
    return ModelSpec(
        title=f'Self-test: {title} ({type_name})', domain=DomainSpec(**size),
        geometry=[block('lower', 0.0, _SIDE), block('upper', _SIDE, 2.0 * _SIDE), *geometry],
        materials=[MaterialSpec('solid', properties=dict(properties), selection=['lower', 'upper'])],
        physics=[PhysicsSpec(_PHYSICS, type_name, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform', dx=cell,
                         mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study)


# ---- solid_interface_layer_stack: uniform stress sigma (stack axis) and tau (x) with nu = 0: u is linear in each
# block, so P1 is exact. Springs below: u(0) = (tau / k_ts, sigma / k_ns); the layer adds the jump (tau / k_t, sigma /
# k_n + t alpha dT (1 + nu) / (1 - nu)). The side faces carry the shear tractions +-tau along the stack axis.
_YOUNGS, _DENSITY = 70e9, 2700.0
_SIGMA, _TAU = 1e6, 0.5e6
_SPRINGS = (2e13, 1e13)                        # k_n, k_t [Pa/m]
_FILM = {'thickness': 10e-6, 'film_youngs_modulus': 0.2e9, 'film_poisson_ratio': 0.35, 'film_expansion': 5e-5}
_RISE = 20.0
_STACK_TYPES = ('solid_mechanics', 'solid_mechanics_3d', 'nonlinear_solid', 'nonlinear_solid_3d')
_PROBE_HEIGHT = 1.5 * _SIDE
_STACK_TOLERANCE = 1e-6                        # float32 material arrays and probe samples


def _stack_spec(type_name):
    three_d = type_name.endswith('_3d')
    axis = 'z' if three_d else 'y'

    def load(name, face, along_x, along_axis):
        values = {'t_x': along_x, 't_y': 0.0, f't_{axis}': along_axis}
        return FeatureSpec(name, 'boundary_load', [face], values)

    features = [
        FeatureSpec('springs', 'spring_support', [f'{axis}_lo'],
                    {'k_normal': _SPRINGS[0], 'k_tangential': _SPRINGS[1]}),
        load('top', f'{axis}_hi', _TAU, _SIGMA), load('right', 'x_hi', 0.0, _TAU), load('left', 'x_lo', 0.0, -_TAU),
        FeatureSpec('film', 'elastic_layer', ['lower'], dict(_FILM)),
        FeatureSpec('heating', 'temperature_change', ['lower', 'upper'], {'delta_T': _RISE}),
        FeatureSpec('along', 'solid_probe', ['p'], {'component': f'u_{axis}'}),
        FeatureSpec('across', 'solid_probe', ['p'], {'component': 'u_x'})]
    place = {'x': 0.5 * _SIDE, 'y': 0.5 * _SIDE, 'z': _PROBE_HEIGHT} if three_d else {'x': 0.5 * _SIDE,
                                                                                      'y': _PROBE_HEIGHT}
    return _stack_model('blocks on springs across an elastic layer', type_name, {'discretization': 'linear'}, features,
                        {'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'alpha': 0.0},
                        StudySpec(type=STATIONARY_STUDY), geometry=[GeometrySpec('p', 'point', place)])


def _check_stack(results_by_name):
    thickness, youngs, poisson, expansion = (_FILM[name] for name in (
        'thickness', 'film_youngs_modulus', 'film_poisson_ratio', 'film_expansion'))
    normal = youngs * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson)) / thickness
    shear = youngs / (2.0 * (1.0 + poisson)) / thickness
    opening = _SIGMA / normal + thickness * expansion * _RISE * (1.0 + poisson) / (1.0 - poisson)
    slip = _TAU / shear
    body = float32_value(_YOUNGS)
    along = _SIGMA / _SPRINGS[0] + _SIGMA * _PROBE_HEIGHT / body + opening
    across = _TAU / _SPRINGS[1] + 2.0 * _TAU * _PROBE_HEIGHT / body + slip
    errors, details = {}, {}
    for name, results in results_by_name.items():
        three_d = name.endswith('_3d')
        area = _SIDE ** 2 if three_d else _SIDE
        axis = 'z' if three_d else 'y'
        film, springs = (results.result(_PHYSICS, feature) for feature in ('film', 'springs'))
        pairs = {
            'u along': (results.result(_PHYSICS, 'along')['values'][-1], along),
            'u across': (results.result(_PHYSICS, 'across')['values'][-1], across),
            'opening': (film['opening_max'], opening), 'opening_min': (film['opening_min'], opening),
            'slip': (film['slip_max'], slip), 'film F': (film[f'F_{axis}'], _SIGMA * area),
            'film F_x': (film['F_x'], _TAU * area),
            'film energy': (film['energy'], 0.5 * area * (_SIGMA ** 2 / normal + _TAU ** 2 / shear)),
            'spring F': (springs[f'F_{axis}'], -_SIGMA * area), 'spring F_x': (springs['F_x'], -_TAU * area),
            'spring energy': (springs['energy'],
                              0.5 * area * (_SIGMA ** 2 / _SPRINGS[0] + _TAU ** 2 / _SPRINGS[1]))}
        for label, (value, reference) in pairs.items():
            errors[f'{name} {label}'] = abs(float(value) / reference - 1.0)
        details[name] = {label: list(map(float, pair)) for label, pair in pairs.items()}
    return scaled_worst_result(errors, {name: _STACK_TOLERANCE for name in errors}, values=details)


# ---- solid_spring_support_vibration: a laterally confined column (M = c11) of height h on springs k and dampers c,
# u = A cos(q y) + B sin(q y), q = omega sqrt(rho / M), kappa = k + j omega c: M u'(0) = kappa u(0), M u'(h) = p give
# A = p / (kappa cos(q h) - M q sin(q h)); force of the springs on the solid -kappa A per area. Undamped modes: q
# tan(q h) = k / M.
_COLUMN_POISSON = 0.3
_COLUMN_SPRING, _COLUMN_DAMPER = 2e13, 3e6     # Pa/m, Pa s/m
_COLUMN_FREQUENCIES = (1e5, 2e5, 4e5)
_COLUMN_PRESSURE = 1.0
_COLUMN_TOLERANCES = {'mode': 1e-5, 'response': 1e-4}   # P2, four elements per block height


def _column_specs():
    features = [FeatureSpec('sides', 'roller', ['x_lo', 'x_hi']),
                FeatureSpec('springs', 'spring_support', ['y_lo'],
                            {'k_normal': _COLUMN_SPRING, 'c_normal': _COLUMN_DAMPER}),
                FeatureSpec('drive', 'boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': _COLUMN_PRESSURE}),
                FeatureSpec('modes', 'resonance_table')]
    properties = {'youngs_modulus': _YOUNGS, 'poisson_ratio': _COLUMN_POISSON, 'rho': _DENSITY}
    studies = {'modes': StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
               'response': StudySpec(type=FREQUENCY_RESPONSE_STUDY,
                                     settings={'frequencies': list(_COLUMN_FREQUENCIES), 'snapshots': 'none'})}
    return {name: _stack_model(f'column on springs, {name}', 'solid_mechanics', {'discretization': 'quadratic'},
                               features if name == 'modes' else features[:-1], properties, study,
                               cell=0.25 * _SIDE)
            for name, study in studies.items()}


def _check_column(results_by_name):
    youngs, poisson, density = (float32_value(value) for value in (_YOUNGS, _COLUMN_POISSON, _DENSITY))
    modulus = youngs * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    height = 2.0 * _SIDE
    low, high = 0.0, 0.5 * math.pi / height
    for _ in range(100):
        middle = 0.5 * (low + high)
        low, high = ((middle, high) if middle * math.tan(middle * height) < _COLUMN_SPRING / modulus
                     else (low, middle))
    mode = low * math.sqrt(modulus / density) / (2.0 * math.pi)
    measured_mode = float(results_by_name['modes'].result(_PHYSICS, 'modes')['rows'][0][1])
    table = results_by_name['response'].result(_PHYSICS, 'springs')
    column = {name: np.array([row[index] for row in table['rows']], dtype=np.float64)
              for index, name in enumerate(table['columns'])}
    forces = column['F_y_re'] + 1j * column['F_y_im']
    expected = []
    for frequency in column['frequency']:
        omega = 2.0 * math.pi * frequency
        q, support = omega * math.sqrt(density / modulus), _COLUMN_SPRING + 1j * omega * _COLUMN_DAMPER
        base = _COLUMN_PRESSURE / (support * cmath.cos(q * height) - modulus * q * cmath.sin(q * height))
        expected.append(-support * base * _SIDE)
    expected = np.array(expected)
    complete = forces.shape == (len(_COLUMN_FREQUENCIES),)
    errors = {'mode': abs(measured_mode / mode - 1.0),
              'response': float(np.abs(forces / expected - 1.0).max()) if complete else math.inf}
    return scaled_worst_result(errors, _COLUMN_TOLERANCES, mode_Hz=[measured_mode, mode],
                               force=[[value.real, value.imag] for value in forces],
                               expected_force=[[value.real, value.imag] for value in expected])


# ---- solid_cohesive_interface_law: blocks 1e6 times stiffer than the interface, the upper one moved by U (cos theta
# along the stack, sin theta along x): the jump is that motion to ~2e-6. In kappa = sqrt(k_n d_n^2 + k_t d_t^2) the
# traction is (1 - D) kappa: kappa up to kappa_0, then falling linearly to 0 at kappa_f = 2 G_c / kappa_0; the energy
# spent is the area under that curve less the elastic part. 'opening' starts with the left half debonded. 'cycle' (a
# time-dependent run): opened to partial damage, closed into compression, opened to failure.
# 'tangent': the evaluation alone, points damaged by one committed step, then a second jump that grows at some and
# closes others, viscous, against central differences.
_BOND = {'specify': 'stiffness', 'k_normal': 1e10, 'k_tangential': 0.8e10, 'normal_strength': 1e6,
         'shear_strength': 1.5e6, 'toughness_normal': 200.0, 'toughness_shear': 500.0}
_BOND_YOUNGS = 1e13
_BOND_STEPS = 20
_BOND_EXPONENTS = {'benzeggagh_kenane': 1.8, 'power_law': 1.2}
# run -> (type, theta [deg], end motion [m], mixed law, bonded share)
_BOND_RUNS = {'opening': ('nonlinear_solid', 0.0, 8e-4, 'benzeggagh_kenane', 0.5),
              'shear': ('nonlinear_solid', 90.0, 9e-4, 'benzeggagh_kenane', 1.0),
              'mixed': ('nonlinear_solid', 50.0, 9e-4, 'power_law', 1.0),
              'mixed_3d': ('nonlinear_solid_3d', 40.0, 9e-4, 'benzeggagh_kenane', 1.0),
              'cycle': ('nonlinear_solid', 0.0, 8e-4, 'benzeggagh_kenane', 1.0)}
_CYCLE_MOTION = '2.5e-4*t - 5.5e-4*max(t - 1, 0) + 7.25e-4*max(t - 2, 0)'   # 0, 2.5e-4, -5e-5, 8e-4 at t = 0, 1, 2, 4
_BOND_TOLERANCES = {'force': 1e-4, 'energy': 1e-4, 'crack': 1e-6, 'tangent': 1e-5}


def _bond_spec(run):
    type_name, angle, end, mixed, share = _BOND_RUNS[run]
    axis = 'z' if type_name.endswith('_3d') else 'y'
    motion = {'u_x': end * math.sin(math.radians(angle)), 'u_y': 0.0}
    motion[f'u_{axis}'] = _CYCLE_MOTION if run == 'cycle' else end * math.cos(math.radians(angle))
    bond = {**_BOND, 'mixed_mode': mixed, 'mixed_mode_exponent': _BOND_EXPONENTS[mixed], 'report': 'history'}
    if share < 1.0:
        bond['initial_crack'] = f'{(1.0 - share) * _SIDE!r} - x'
    settings = {'discretization': 'linear', 'load_steps': _BOND_STEPS}
    study = StudySpec(type=STATIONARY_STUDY)
    if run == 'cycle':
        settings['time_step'] = 0.1
        study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 4.0})
    return _stack_model(f'cohesive interface, {run}', type_name, settings,
                        [FeatureSpec('base', 'fixed', [f'{axis}_lo']),
                         FeatureSpec('pull', 'displacement', [f'{axis}_hi'], motion),
                         FeatureSpec('bond', 'cohesive_interface', ['lower'], bond)],
                        {'youngs_modulus': _BOND_YOUNGS, 'poisson_ratio': 0.0}, study)


def _bond_specs():
    return {run: _bond_spec(run) for run in _BOND_RUNS}


def _bond_thresholds(angle, mixed) -> tuple:
    """(kappa per motion, kappa_0, kappa_f) of a proportional jump at theta [rad]."""
    along, across = math.cos(angle), math.sin(angle)
    normal, shear = _BOND['k_normal'] * along ** 2, _BOND['k_tangential'] * across ** 2
    rate = math.sqrt(normal + shear)
    share = shear / (normal + shear)
    onset = 1.0 / math.hypot(_BOND['k_normal'] * along / _BOND['normal_strength'],
                             _BOND['k_tangential'] * across / _BOND['shear_strength'])   # motion at the peak
    first, second, power = _BOND['toughness_normal'], _BOND['toughness_shear'], _BOND_EXPONENTS[mixed]
    toughness = (first + (second - first) * share ** power if mixed == 'benzeggagh_kenane' else
                 (((1.0 - share) / first) ** power + (share / second) ** power) ** (-1.0 / power))
    return rate, rate * onset, 2.0 * toughness / (rate * onset)


def _bond_curve(motions, angle, mixed) -> np.ndarray:
    """Rows (normal traction, energy spent per area) along the motions of a bonded point."""
    rate, onset, final = _bond_thresholds(angle, mixed)
    largest, rows = 0.0, []
    for motion in motions:
        largest = max(largest, rate * motion)
        top = min(max(largest, onset), final)
        carried = onset * (final - top) / (final - onset)         # (1 - D) kappa on the envelope
        spent = (0.5 * onset ** 2 + 0.5 * (onset + carried) * (top - onset) - 0.5 * carried * top)
        intact = 1.0 if motion < 0.0 else carried / top
        rows.append((intact * _BOND['k_normal'] * motion * math.cos(angle), spent))
    return np.array(rows)


def _tangent_error() -> float:
    """Largest difference between the cohesive tangent and central differences of its force, over the largest entry."""
    from .cohesive import CohesiveInterface, CohesiveLaw
    from .interface_terms import FacetRule
    rng = np.random.default_rng(11)
    count = 6
    law = CohesiveLaw((_BOND['k_normal'], _BOND['k_tangential']), (_BOND['normal_strength'], _BOND['shear_strength']),
                      (_BOND['toughness_normal'], _BOND['toughness_shear']), exponent=1.8)
    term = CohesiveInterface('tangent', np.arange(count), np.arange(count), law, viscosity=0.5)
    angles = rng.uniform(0.0, 2.0 * math.pi, (count, 1))
    rule = object.__new__(FacetRule)   # two nodal points per facet of any direction, no mesh
    rule.facets, rule.dimension, rule.basis = np.arange(count), 2, np.eye(2)
    rule.weights = rule.measure = rng.uniform(0.5, 1.0, (count, 2))
    rule.normals = np.broadcast_to(np.stack([np.cos(angles), np.sin(angles)], axis=-1), (count, 2, 2))
    term.rule, term.n_vector = rule, 8 * count
    term._place(np.arange(4 * count).reshape(count, 4), np.zeros((count, 8, 8)))
    term.bind()

    def displacement(openings, slips):
        across = np.stack([-rule.normals[..., 1], rule.normals[..., 0]], axis=-1)
        nodal = np.zeros((count, 4, 2))
        nodal[:, 2:] = openings[..., None] * rule.normals + slips[..., None] * across
        return nodal.reshape(-1)

    openings, slips = rng.uniform(1.3e-4, 1.8e-4, (count, 2)), rng.uniform(-1.5e-4, 1.5e-4, (count, 2))
    first = term.evaluate(displacement(openings, slips), 1.0, term.n_vector)
    term.accept(first[2])
    factors = np.where(np.arange(2 * count).reshape(count, 2) % 3 == 0, -0.4, 1.2)   # some points close
    state = displacement(openings * factors, slips * 1.1)
    blocks = term.evaluate(state, 1.5, term.n_vector)[1]()[0][1]
    matrix = np.zeros((term.n_vector, term.n_vector))
    for rows, block in zip(term.vector_local, blocks):
        matrix[np.ix_(rows, rows)] += block
    step, worst = 1e-9, 0.0
    for column in range(term.n_vector):
        shift = np.zeros(term.n_vector)
        shift[column] = step
        forces = [term.evaluate(state + sign * shift, 1.5, term.n_vector)[0] for sign in (1.0, -1.0)]
        worst = max(worst, float(np.abs((forces[1] - forces[0]) / (2.0 * step) - matrix[:, column]).max()))
    return worst / float(np.abs(matrix).max())


def _cycle_motion(time) -> float:
    return 2.5e-4 * time - 5.5e-4 * max(time - 1.0, 0.0) + 7.25e-4 * max(time - 2.0, 0.0)


def _check_bond(results_by_name):
    errors, tolerances, details = {'tangent': _tangent_error()}, {'tangent': _BOND_TOLERANCES['tangent']}, {}
    for run, results in results_by_name.items():
        type_name, angle, end, mixed, share = _BOND_RUNS[run]
        table = results.result(_PHYSICS, 'bond')
        column = {name: np.array([row[index] for row in table['rows']], dtype=np.float64)
                  for index, name in enumerate(table['columns'])}
        motions = ([_cycle_motion(time) for time in column['time']] if run == 'cycle' else
                   list(end * column['load_factor']))
        area = _SIDE ** 2 if type_name.endswith('_3d') else _SIDE
        curve = _bond_curve(motions, math.radians(angle), mixed) * share * area
        force_scale = float(np.abs(curve[:, 0]).max()) if angle < 90.0 else math.inf   # pure shear: no normal force
        energy_scale = float(curve[-1, 1])
        errors[f'{run} force'] = float(np.abs(column['force_n'] - curve[:, 0]).max()) / force_scale
        errors[f'{run} energy'] = float(np.abs(column['dissipated_energy'] - curve[:, 1]).max()) / energy_scale
        errors[f'{run} crack'] = abs(column['crack_area'][-1] / area - 1.0) + abs(
            (column['crack_area'][0] / area) - (1.0 - share))
        for name in ('force', 'energy', 'crack'):
            tolerances[f'{run} {name}'] = _BOND_TOLERANCES[name]
        details[run] = {'motion': [float(value) for value in motions], 'expected': curve.tolist(),
                        'force_n': column['force_n'].tolist(), 'dissipated': column['dissipated_energy'].tolist()}
    return scaled_worst_result(errors, tolerances, curves=details)


# ---- solid_split_points: a film that ends at half width (upper block against the insert) and a crack from x_lo to half
# width in the upper block. {point: (x / side, height / side), two displacements there}; the crack in 2D only
_SPLIT_POINTS = {'bonded': (0.25, 1.0, False), 'rim': (0.5, 1.0, False), 'film': (0.75, 1.0, True),
                 'film_end': (1.0, 1.0, True), 'mouth': (0.0, 1.5, True), 'faces': (0.25, 1.5, True),
                 'tip': (0.5, 1.5, False), 'ahead': (0.75, 1.5, False), 'corner': (0.0, 0.0, False)}


def _split_points_spec(type_name):
    three_d = type_name.endswith('_3d')
    places = {name: {'x': x * _SIDE, **({'y': 0.5 * _SIDE, 'z': height * _SIDE} if three_d else
                                        {'y': height * _SIDE})} for name, (x, height, _) in _SPLIT_POINTS.items()}
    right = {'x0': 0.5 * _SIDE, 'x1': _SIDE, 'y0': 0.0, 'y1': _SIDE, **({'z0': 0.0, 'z1': _SIDE} if three_d else {})}
    geometry = [GeometrySpec('insert', 'box' if three_d else 'rectangle', right),
                *(GeometrySpec(name, 'point', place) for name, place in places.items())]
    features = [FeatureSpec('hold', 'fixed', ['z_lo' if three_d else 'y_lo']),
                FeatureSpec('film', 'elastic_layer', ['upper'], {**_FILM, 'against': ['insert']}),
                *(FeatureSpec(f'at_{name}', 'solid_probe', [name], {'component': 'u_x'}) for name in places)]
    if not three_d:
        geometry.append(GeometrySpec('slit', 'line', {'x0': 0.0, 'y0': 1.5 * _SIDE, 'x1': 0.5 * _SIDE,
                                                      'y1': 1.5 * _SIDE}))
        features.append(FeatureSpec('crack', 'crack', ['slit'], {'results': 'none'}))
    return places, _stack_model('points on a split', type_name, {'discretization': 'linear'}, features,
                                {'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0}, StudySpec(type=STATIONARY_STUDY),
                                geometry=geometry, cell=0.25 * _SIDE)


def _check_split_points(_):
    from ...model.builder import build
    from ...model.validate import validate
    checks = SubChecks()
    for type_name in ('solid_mechanics', 'nonlinear_solid_3d'):
        three_d = type_name.endswith('_3d')
        places, spec = _split_points_spec(type_name)
        warned = [issue.message for issue in validate(spec) if 'two displacements' in issue.message]
        solver = build(spec).sim.physics[_PHYSICS]
        points = np.asarray(solver.system.mesh.points, dtype=np.float64)
        for name, place in places.items():
            expected = _SPLIT_POINTS[name][2] and not (three_d and name in ('mouth', 'faces'))
            node = np.argmin(np.linalg.norm(points - list(place.values()), axis=1))
            checks.add(f'{type_name} {name} drawing', any(f"'{name}'" in text for text in warned) == expected)
            checks.add(f'{type_name} {name} mesh', bool(solver.doubled_nodes(node)) == expected)
    return checks.result()


# ---- solid_interface_crack_energy: two strips (height h each, nu = 0) heated by +dT and cooled by -dT, bonded by a
# layer from _STRIP_CRACK to the clamped end. Cracked arms are free of stress; the bonded strip (height 2 h, mismatch
# +-e, e = alpha dT) keeps the best-fitting curvature 3 e / (2 h) and the energy E h e^2 / 4 per area, which is the
# energy release rate of a crack far from both ends, whatever the layer. nonlinear_solid: a cohesive layer below its
# strength, toughness twice that energy.
_STRIP = {'length': 4e-3, 'height': 2e-4, 'cell': 1e-4}
_STRIP_CRACK = 1e-3
_STRIP_MISMATCH = 1e-3
_STRIP_LAYER = 1e13                            # [Pa/m]: E / k = 7e-3 m, far longer than a cell
_STRIP_STRENGTH = 1e7                          # [Pa]: sqrt(2 k G) = 8.4e6 (no damage) < it < sqrt(2 k G_c) = 1.18e7
_STRIP_TOLERANCE = 3e-3                        # measured 2e-5 (2D) and 8e-4 (3D) at this mesh


def _crack_energy() -> float:
    return 0.25 * _YOUNGS * _STRIP['height'] * _STRIP_MISMATCH ** 2


def _strips_spec(type_name):
    three_d, height, length, cell = type_name.endswith('_3d'), _STRIP['height'], _STRIP['length'], _STRIP['cell']

    def strip(name, low):
        bounds = {'x0': 0.0, 'x1': length, 'y0': 0.0 if three_d else low, 'y1': cell if three_d else low + height}
        if three_d:
            bounds.update(z0=low, z1=low + height)
        return GeometrySpec(name, 'box' if three_d else 'rectangle', bounds)

    layer = {'specify': 'stiffness', 'k_normal': _STRIP_LAYER, 'k_tangential': _STRIP_LAYER,
             'initial_crack': f'{_STRIP_CRACK}-x', 'report': 'crack_fronts'}
    if type_name == 'nonlinear_solid':
        kind = 'cohesive_interface'
        layer.update(normal_strength=_STRIP_STRENGTH, shear_strength=_STRIP_STRENGTH,
                     toughness_normal=2.0 * _crack_energy(), toughness_shear=2.0 * _crack_energy())
    else:
        kind = 'elastic_layer'
        layer['critical_energy'] = 2.0 * _crack_energy()
    features = [FeatureSpec('end', 'fixed', ['x_hi']), FeatureSpec('bond', kind, ['lower'], layer),
                FeatureSpec('hot', 'temperature_change', ['upper'], {'delta_T': 100.0}),
                FeatureSpec('cold', 'temperature_change', ['lower'], {'delta_T': -100.0})]
    size = {'size_x': length, 'size_y': cell, 'size_z': 2.0 * height} if three_d else {'size_x': length,
                                                                                      'size_y': 2.0 * height}
    properties = {'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'alpha': _STRIP_MISMATCH / 100.0}
    return ModelSpec(
        title=f'Self-test: heated strips with a crack between them ({type_name})', domain=DomainSpec(**size),
        geometry=[strip('lower', 0.0), strip('upper', height)],
        materials=[MaterialSpec('solid', properties=properties, selection=['lower', 'upper'])],
        physics=[PhysicsSpec(_PHYSICS, type_name, settings={'discretization': 'quadratic'}, features=features)],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform', dx=cell,
                         mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _check_strips(results):
    checks, expected = SubChecks(), _crack_energy()
    for name, run in results.items():
        rows = run.rows(f'{_PHYSICS}.bond')
        for quantity, value, reference in (('G', 'G', expected), ('ratio', 'G_to_critical', 0.5)):
            checks.add_error(f'{name}.{quantity}', max(abs(row[value] / reference - 1.0) for row in rows),
                             _STRIP_TOLERANCE)
        checks.add_error(f'{name}.front', max(abs(row['x'] / _STRIP_CRACK - 1.0) for row in rows), 1e-6)
    return checks.result()


INTERFACE_LAYER_CASES = (
    SelfTestCase(
        'solid_interface_layer_stack', 'Blocks on springs across a thin elastic layer',
        'Two blocks (nu = 0, P1 triangles / tetrahedra; solid_mechanics, solid_mechanics_3d, nonlinear_solid, '
        'nonlinear_solid_3d) on a spring support, joined by an elastic_layer, under uniform tension and shear with a '
        'heated film: displacement, opening and slip, forces and energies of layer and springs against the series of '
        'springs (exact in P1; float32 inputs).',
        lambda: {name: _stack_spec(name) for name in _STACK_TYPES}, _check_stack, max_wall_time=60.0),
    SelfTestCase(
        'solid_spring_support_vibration', 'Column on springs and dampers',
        'A laterally confined column (P2 triangles) on a spring support with damping: the first eigenfrequency against '
        'q tan(q h) = k / M and the complex force of the springs in a frequency response against the 1D wave '
        'solution.',
        _column_specs, _check_column, max_wall_time=60.0),
    SelfTestCase(
        'solid_cohesive_interface_law', 'Cohesive interface: traction-separation and energy',
        'cohesive_interface between nearly rigid blocks (nonlinear_solid, nonlinear_solid_3d): normal force, '
        'dissipated energy and crack size per increment against the bilinear law in opening (half of it debonded from '
        'the start), shear, mixed mode (Benzeggagh-Kenane, power law) and an unloading cycle through compression; the '
        'consistent tangent of damaged points against central differences.',
        _bond_specs, _check_bond, max_wall_time=60.0),
    SelfTestCase(
        'solid_split_points', 'Points on an interface or crack: drawing against mesh',
        'Points on, at the end of and beside an elastic layer (2D, 3D) and a crack (2D): the check before the build, '
        'which reads the drawing, and the split mesh must name the same ones as having two displacements. Nothing is '
        'solved.',
        no_runs, _check_split_points, max_wall_time=30.0),
    SelfTestCase(
        'solid_interface_crack_energy', 'Energy release rate of a crack in a bonded interface',
        'Two strips with opposite temperature changes, bonded by a layer up to a crack (solid_mechanics, '
        'solid_mechanics_3d, nonlinear_solid_3d: elastic_layer with initial_crack; nonlinear_solid: '
        'cohesive_interface): G at the front against the energy E h (alpha dT)^2 / 4 per area that the bonded part '
        'stores and the cracked part does not, and its ratio to the critical energy.',
        lambda: {name: _strips_spec(name) for name in _STACK_TYPES}, _check_strips, max_wall_time=60.0),
)
