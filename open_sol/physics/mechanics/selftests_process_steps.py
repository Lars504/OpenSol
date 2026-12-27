"""Self-tests of process steps (definition.py, definition3d.py register them): curvature of a strip with a film on
either side against beam theory for both orders of the deposits, with a cooling and an etch step; a film released from a
deformed sacrificial layer, which ends free of stress and, clamped at both ends, rings as the same film in plain
tension; the deposition table of a blanket wafer against the bimetal formula, Stoney and the beam; the refusals."""
import copy

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)
from .selftests_laminate import bimetal_curvature

_PHYSICS = 'structure'
_UM = 1e-6


def _step(name, action, temperature=300.0, domains=()):
    return FeatureSpec(name, 'process_step', list(domains), {'action': action, 'temperature': temperature})


def _model(title, size, layers, features, order, study=None, materials=None, settings=None, depth=None):
    """Layers {name: (low, high)} [m] stacked along y (3D: z) over the whole length size, P2 / P1 builtin mesh of cells
    of 1 um; materials {layer: properties} (a layer left out is void)."""
    three_d = depth is not None
    height = max(high for _, high in layers.values())

    def drawn(name, low, high):
        if three_d:
            return GeometrySpec(name, 'box', {'x0': 0.0, 'x1': size, 'y0': 0.0, 'y1': depth, 'z0': low, 'z1': high})
        return GeometrySpec(name, 'rectangle', {'x0': 0.0, 'x1': size, 'y0': low, 'y1': high})
    domain = ({'size_x': size, 'size_y': depth, 'size_z': height} if three_d else {'size_x': size, 'size_y': height})
    base = {'discretization': order} if three_d else {'discretization': order, 'out_of_plane': 'plane_stress'}
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(**domain),
        geometry=[drawn(name, *heights) for name, heights in layers.items()],
        materials=[MaterialSpec(f'{name}_material', properties=dict(properties), selection=[name])
                   for name, properties in materials.items()],
        physics=[PhysicsSpec(_PHYSICS, 'solid_mechanics_3d' if three_d else 'solid_mechanics',
                             settings={**base, **(settings or {})}, features=list(features))],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform', dx=_UM,
                         mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study or StudySpec(type=STATIONARY_STUDY))


# ---- process_steps_film_order: with nu = 0 the laminate strain is the exact field away from the free end (P2 holds
# it), also at the clamped end but for the different thermal expansion of the layers across, so the middle of the strip
# bends as a beam whose films keep the strain they were born with
_STRIP = 54.0 * _UM
_STRIP_LAYERS = {'under': (0.0, _UM), 'base': (_UM, 5.0 * _UM), 'over': (5.0 * _UM, 6.0 * _UM)}
_STRIP_DATA = {'base': (150e9, 3e-6, 0.0), 'over': (200e9, 6e-6, 300e6), 'under': (100e9, 1e-6, 200e6)}   # E, alpha, s
_FIT_SHARE = 0.4                    # ends 2.7 strip heights away: their stress decays as about exp(-4 x / h)
_BEAM_TOLERANCE = 5e-4              # that decay on this mesh (estimate, uncalibrated)
_FORCE_TOLERANCE = 1e-3             # net force / force of the film left: 0 (u = x is a test function) but for the node
                                    # means inside a layer near its ends (measured 4e-4); a stress that mixes the two
                                    # sides of the outlines gives 0.07
_ORDERS = {'over first': ('over', 'under'), 'under first': ('under', 'over')}


def _strip_steps(order):
    """(name, action, temperature, layer or None) of the process."""
    first, second = order
    return (('first', 'deposit', 500.0, first), ('second', 'deposit', 400.0, second),
            ('cool', 'temperature', 300.0, None), ('etch', 'remove', 300.0, first))


def _strip_specs():
    materials = {name: {'youngs_modulus': youngs, 'poisson_ratio': 0.0, 'alpha': alpha, 'initial_stress_xx': stress}
                 for name, (youngs, alpha, stress) in _STRIP_DATA.items()}
    specs = {}
    for name, order in _ORDERS.items():
        steps = [_step(step, action, temperature, [layer] if layer else [])
                 for step, action, temperature, layer in _strip_steps(order)]
        specs[name] = _model(f'strip with films on both sides, {name}', _STRIP, _STRIP_LAYERS, [
            FeatureSpec('root', 'fixed', ['x_lo']), *steps,
            FeatureSpec('shape', 'process_history', ['base'],
                        {'normal': 'y', 'side': 'upper', 'fit_share': _FIT_SHARE})], 'quadratic', materials=materials)
        specs[name].derived_values = [
            DerivedValueSpec('net_force', f'{_PHYSICS}_stress_xx', operation='integral'),
            DerivedValueSpec('film_force', f'{_PHYSICS}_stress_xx', [order[1]], 'integral')]
    return specs


def _beam_curvatures(data, layers, start, steps) -> list:
    """Curvature w'' [1/m] of the beam before the first and after every step: strain e - y w'', a layer born at (e_b,
    w''_b, T_b) has the stress E (e - e_b - y (w'' - w''_b) - alpha (T - T_b)) + s; no net force and moment."""
    def solve(born, temperature):
        matrix, load = np.zeros((2, 2)), np.zeros(2)
        for name, (strain, curvature, birth) in born.items():
            youngs, alpha, stress = data[name]
            low, high = (height / _UM for height in layers[name])
            area, first, second = high - low, (high ** 2 - low ** 2) / 2.0, (high ** 3 - low ** 3) / 3.0
            block = youngs * np.array([[area, -first], [first, -second]])
            matrix += block
            load += (block @ (strain, curvature)
                     + (youngs * alpha * (temperature - birth) - stress) * np.array([area, first]))
        return np.linalg.solve(matrix, load)
    temperature = steps[0][2]
    born = {start: (0.0, 0.0, temperature)}
    result = [solve(born, temperature)[1]]
    for _, action, temperature, layer in steps:
        if action == 'deposit':
            born[layer] = (*solve(born, temperature), temperature)
        elif action == 'remove':
            del born[layer]
        result.append(solve(born, temperature)[1])
    return [value / _UM for value in result]


def _strip_data():
    return {name: tuple(float32_value(value) for value in values) for name, values in _STRIP_DATA.items()}


def _check_strip(results_by_name):
    checks = SubChecks()
    data, last = _strip_data(), {}
    for name, order in _ORDERS.items():
        table = results_by_name[name].result(_PHYSICS, 'shape')
        expected = _beam_curvatures(data, _STRIP_LAYERS, 'base', _strip_steps(order))
        scale = max(abs(value) for value in expected)
        column, bow = table['columns'].index('curvature'), table['columns'].index('bow')
        checks.add(f'{name}: one row per state', len(table['rows']) == len(expected), len(table['rows']))
        for row, value in zip(table['rows'], expected):
            checks.add_error(f'{name}: curvature after {row[1]}', abs(row[column] - value) / scale, _BEAM_TOLERANCE,
                             value=row[column], expected=value)
            checks.add_error(f'{name}: bow after {row[1]}', abs(row[bow] + value * _STRIP ** 2 / 8.0)
                             / (scale * _STRIP ** 2 / 8.0), _BEAM_TOLERANCE)
        last[name] = expected[3]
        forces = results_by_name[name].summary()['derived']
        checks.add_error(f'{name}: no net force', abs(float(forces['net_force']) / float(forces['film_force'])),
                         _FORCE_TOLERANCE)
    first, second = last.values()   # what a model without births would not see
    checks.add_bound('the order changes the curvature', abs(first - second) / abs(first), 0.02, at_least=True)
    return checks.result()


# ---- process_steps_release, _release_3d: nu = 0, the sacrificial layer relaxes and deforms before the film lands on
# it. After its removal u = u_b - (s / E) x has no stress at all and keeps the clamped end, for any u_b on any mesh.
# With an unstressed sacrificial layer u_b = 0 and the end moves by s L / E.
# Clamped at both ends the film keeps u = u_b, so its stress is s everywhere: K_sigma must not see u_b, and the
# frequencies are those of a film drawn in plain tension on the same mesh.
_RELEASE_LAYERS = {'substrate': (0.0, _UM), 'spacer': (_UM, 2.0 * _UM), 'film': (2.0 * _UM, 3.0 * _UM)}
_FILM_YOUNGS, _FILM_STRESS, _SPACER_STRESS, _FILM_DENSITY = 100e9, 2e8, 1.5e8, 2000.0
_RELEASE_LENGTH = {False: 12.0 * _UM, True: 4.0 * _UM}      # 3D or not
_EXACT_TOLERANCE = 1e-6             # exact discrete solutions: round-off of the direct solver, float32 material values
_MODE_TOLERANCE = 1e-5              # two eigenvalue solves of one pencil up to round-off


def _release_materials(three_d, spacer_stress, film_only=False):
    normal = 'zz' if three_d else 'yy'
    solid = {'youngs_modulus': _FILM_YOUNGS, 'poisson_ratio': 0.0, 'rho': _FILM_DENSITY}
    materials = {'substrate': solid, 'spacer': {**solid, f'initial_stress_{normal}': spacer_stress},
                 'film': {**solid, 'initial_stress_xx': _FILM_STRESS}}
    if film_only:
        del materials['spacer']
    return materials


def _release_spec(title, three_d, spacer_stress, **options):
    ground = 'z_lo' if three_d else 'y_lo'
    features = [FeatureSpec('root', 'fixed', ['x_lo']), FeatureSpec('ground', 'fixed', [ground]),
                _step('spacer_on', 'deposit', domains=['spacer']), _step('film_on', 'deposit', domains=['film']),
                _step('release', 'remove', domains=['spacer'])]
    return _model(title, _RELEASE_LENGTH[three_d], _RELEASE_LAYERS, features, 'linear' if three_d else 'quadratic',
                  materials=_release_materials(three_d, spacer_stress), depth=2.0 * _UM if three_d else None, **options)


def _release_specs(three_d):
    specs = {'stressed spacer': _release_spec('film released from a stressed layer', three_d, _SPACER_STRESS),
             'relaxed spacer': _release_spec('film released from a relaxed layer', three_d, 0.0)}
    if three_d:
        return specs
    study = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2})
    settings = {'stress_stiffening': True}
    bridge = _release_spec('released bridge', False, _SPACER_STRESS, study=study, settings=settings)
    drawn = _model('bridge drawn in tension', _RELEASE_LENGTH[False], _RELEASE_LAYERS, [
        FeatureSpec('root', 'fixed', ['x_lo']), FeatureSpec('ground', 'fixed', ['y_lo'])], 'quadratic', study=study,
        materials=_release_materials(False, 0.0, film_only=True), settings=settings)
    for spec in (bridge, drawn):
        spec.physics[0].features += [FeatureSpec('far_end', 'fixed', ['x_hi']), FeatureSpec('modes', 'resonance_table')]
    return {**specs, 'released bridge': bridge, 'bridge in tension': drawn}


def _check_release(three_d):
    def check(results_by_name):
        checks = SubChecks()
        stress, youngs = float32_value(_FILM_STRESS), float32_value(_FILM_YOUNGS)
        for name in ('stressed spacer', 'relaxed spacer'):
            results = results_by_name[name]
            before, after = (results.result(_PHYSICS, step) for step in ('film_on', 'release'))
            checks.add_bound(f'{name}: the film is stressed before', before['von_mises_max'] / stress, 0.5,
                             at_least=True)
            checks.add_error(f'{name}: no stress after the release', after['von_mises_max'] / stress, _EXACT_TOLERANCE)
            checks.add(f'{name}: the spacer is gone', 'spacer' not in [row[0] for row in after['rows']])
        checks.add_relative('relaxed spacer: end displacement s L / E',
                            results_by_name['relaxed spacer'].result(_PHYSICS, 'release')['displacement_max'],
                            stress * _RELEASE_LENGTH[three_d] / youngs, _EXACT_TOLERANCE)
        if not three_d:
            pairs = zip(*(results_by_name[name].result(_PHYSICS, 'modes')['rows']
                          for name in ('released bridge', 'bridge in tension')))
            for number, (released, drawn) in enumerate(pairs, 1):
                checks.add_relative(f'bridge: frequency {number}', released[1], drawn[1], _MODE_TOLERANCE)
        return checks.result()
    return check


# ---- process_steps_blanket_wafer: laminate.blanket_states and the feature deposition_table
_WAFER, _THICK_FILM, _THIN_FILM = (500e-6, 150e9), (50e-6, 200e9), (0.05e-6, 200e9)
_WAFER_NU, _WAFER_FILM_STRESS, _WAFER_ALPHA, _WAFER_COOLING = 0.25, 1e8, 5e-6, -100.0
_SECTION_TOLERANCE = 1e-9
_STONEY_TOLERANCE = 1e-3            # thickness ratio 1e-4: a few times that ratio


def _blanket_specs():
    features = [FeatureSpec('edge', 'clamped', ['x_lo'])]
    for name, (thickness, youngs), stress in (('wafer', _WAFER, 0.0), ('film', _THICK_FILM, _WAFER_FILM_STRESS)):
        features.append(FeatureSpec(name, 'layer', ['sheet'], {'thickness': thickness, 'constants': 'isotropic',
                                                               'E': youngs, 'nu': _WAFER_NU, 'stress_1': stress}))
    features.append(FeatureSpec('steps', 'deposition_table', ['sheet'], {'diameter': 0.1}))
    side = 1e-2
    return {'wafer': ModelSpec(
        title='Self-test: deposition table of a wafer', domain=DomainSpec(size_x=side, size_y=side),
        geometry=[GeometrySpec('sheet', 'rectangle', {'x0': 0.0, 'x1': side, 'y0': 0.0, 'y1': side})],
        materials=[MaterialSpec('base', properties={'youngs_modulus': 1e11, 'poisson_ratio': 0.2},
                                selection=['sheet'])],
        physics=[PhysicsSpec(_PHYSICS, 'plate', settings={'thickness': 5e-4}, features=features)],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=0.5 * side)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))}


def _check_blanket(results_by_name):
    from .laminate import Layer, blanket_states
    checks = SubChecks()

    def layer(name, data, stress=0.0, alpha=0.0, nu=_WAFER_NU):
        thickness, youngs = data
        shear = youngs / (2.0 * (1.0 + nu))
        return Layer(name, np.ones(1, dtype=bool), thickness, (youngs, youngs, nu, shear, shear, shear),
                     expansion=(alpha, alpha), stress=(stress, stress, 0.0))

    def free_strain(film):
        return -_WAFER_FILM_STRESS * (1.0 - _WAFER_NU) / film[1]
    # one film: the bimetal formula (w'' = -kappa), also for a cooling, and Stoney's limit
    thick = blanket_states([layer('wafer', _WAFER), layer('film', _THICK_FILM, _WAFER_FILM_STRESS)], [300.0, 300.0])
    expected = -bimetal_curvature(_WAFER, _THICK_FILM, free_strain(_THICK_FILM))
    checks.add_relative('stressed film', thick[-1]['curvature'][0], expected, _SECTION_TOLERANCE)
    cooled = blanket_states([layer('wafer', _WAFER), layer('film', _THICK_FILM, alpha=_WAFER_ALPHA)], [400.0, 400.0],
                            400.0 + _WAFER_COOLING)
    checks.add_relative('cooled film', cooled[-1]['curvature'][1],
                        -bimetal_curvature(_WAFER, _THICK_FILM, _WAFER_ALPHA * _WAFER_COOLING), _SECTION_TOLERANCE)
    thin = blanket_states([layer('wafer', _WAFER), layer('film', _THIN_FILM, _WAFER_FILM_STRESS)], [300.0, 300.0])
    checks.add_relative('Stoney', thin[-1]['curvature'][0], 6.0 * _WAFER_FILM_STRESS * _THIN_FILM[0]
                        * (1.0 - _WAFER_NU) / (_WAFER[1] * _WAFER[0] ** 2), _STONEY_TOLERANCE)
    # three layers at three temperatures and a cooling, nu = 0: the beam of process_steps_film_order
    names = ('base', 'under', 'over')
    bounds, height = {}, 0.0
    for name in names:
        thickness = _STRIP_LAYERS[name][1] - _STRIP_LAYERS[name][0]
        bounds[name], height = (height, height + thickness), height + thickness
    layers = [layer(name, (bounds[name][1] - bounds[name][0], _STRIP_DATA[name][0]), _STRIP_DATA[name][2],
                    _STRIP_DATA[name][1], nu=0.0) for name in names]
    states = blanket_states(layers, [500.0, 450.0, 400.0], 300.0)
    # the beam starts at the wafer's temperature: a temperature step that changes nothing puts it there
    beam = _beam_curvatures(_STRIP_DATA, bounds, 'base', (
        ('hot', 'temperature', 500.0, None), ('one', 'deposit', 450.0, 'under'), ('two', 'deposit', 400.0, 'over'),
        ('cool', 'temperature', 300.0, None)))[1:]
    for index, (state, value) in enumerate(zip(states, beam)):
        checks.add_error(f'three layers: state {index}', abs(state['curvature'][0] - value) / abs(beam[-1]),
                         _SECTION_TOLERANCE)
    table = results_by_name['wafer'].result(_PHYSICS, 'steps')
    checks.add_relative('deposition_table: curvature', table['curvature_xx'], expected, _SECTION_TOLERANCE)
    checks.add_relative('deposition_table: bow', table['bow'], -expected * 0.1 ** 2 / 8.0, _SECTION_TOLERANCE)
    share = (1.0 - _WAFER_NU) / 4.0 * (table['bow'] / (_WAFER[0] + _THICK_FILM[0])) ** 2
    checks.add_relative('deposition_table: overestimate', table['overestimate'], share, _SECTION_TOLERANCE)
    checks.add('deposition_table: warned of a large bow', bool(table['warnings']) == (share > 0.05))
    return checks.result()


# ---- process_steps_rules: validation only
def _rules():
    """{name: (spec, words of the expected error or None)}."""
    base = _release_spec('refusals', False, 0.0)

    def changed(*features, study=None, **settings):
        spec = copy.deepcopy(base)
        spec.physics[0].features += features
        spec.physics[0].settings.update(settings)
        if study is not None:
            spec.study = study
        return spec
    return {
        'the model itself': (changed(), None),
        'deposit twice': (changed(_step('again', 'deposit', domains=['film'])), 'there already'),
        'remove what is gone': (changed(_step('again', 'remove', domains=['spacer'])), 'not there'),
        'deposit after a removal': (changed(_step('again', 'deposit', domains=['spacer'])), None),
        'deposit nothing': (changed(_step('empty', 'deposit')), 'select the domains'),
        'temperature with domains': (changed(_step('warm', 'temperature', 400.0, ['film'])), 'clear its selection'),
        'hold on a film': (changed(FeatureSpec('hold', 'fixed_domain', ['film'])), 'deposits or removes it'),
        'temperature_change': (changed(FeatureSpec('hot', 'temperature_change', ['film'], {'delta_T': 1.0})),
                               'temperature_change'),
        'geometric_nonlinearity': (changed(geometric_nonlinearity=True), 'geometric_nonlinearity'),
        'frequency response': (changed(study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [1e6]})),
                               'are solved in')}


def _check_rules(_):
    from ...model.validate import validate
    checks = SubChecks()
    for name, (spec, phrase) in _rules().items():
        found = [issue.message for issue in validate(spec) if issue.level == 'error']
        if phrase is None:
            checks.add(name, not found, found=found[:2])
        else:
            checks.add(name, any(phrase in message for message in found), found=found[:2])
    return checks.result()


_RELEASE_TEXT = ('A film (nu = 0) lands on a sacrificial layer that has already deformed under its own stress and is '
                 'released from it: no stress is left anywhere, exactly on any mesh; on an unstressed layer its end '
                 'moves by s L / E.')

PROCESS_STEP_CASES_2D = (
    SelfTestCase(
        name='process_steps_film_order', label='Process steps: strip with two films, both orders',
        description=('A strip (nu = 0, P2 triangles) gets a stressed film on either side at two temperatures, cools '
                     'and loses the first film: curvature and bow after every step against beam theory with the strain '
                     f'at the deposit kept per film ({_BEAM_TOLERANCE:g} of the largest: ends 2.7 heights from the '
                     'fit), for both orders of the deposits, whose curvatures differ; the integral of stress_xx over '
                     f'the window is 0 ({_FORCE_TOLERANCE:g} of the force of the film left).'),
        specs=_strip_specs, check=_check_strip, max_wall_time=60.0),
    SelfTestCase(
        name='process_steps_release', label='Process steps: film released from a deformed layer',
        description=(f'{_RELEASE_TEXT} Clamped at both ends the released film has the frequencies of a film drawn in '
                     f'plain tension on the same mesh ({_MODE_TOLERANCE:g}).'),
        specs=lambda: _release_specs(False), check=_check_release(False), max_wall_time=60.0),
    SelfTestCase(
        name='process_steps_blanket_wafer', label='Wafer bow layer by layer',
        description=('laminate.blanket_states and the plate feature deposition_table: a stressed and a cooled film '
                     'against the bimetal formula, a thin film against Stoney, three layers at three temperatures '
                     'against beam theory, bow and the share by which small-deflection theory overstates it.'),
        specs=_blanket_specs, check=_check_blanket, max_wall_time=60.0),
    SelfTestCase(
        name='process_steps_rules', label='Process steps: refusals',
        description='Validation of repeated deposits, removals of absent domains, empty steps, holds on films and '
                    'settings, features and studies the steps do not cover.',
        specs=no_runs, check=_check_rules, max_wall_time=60.0),
)
PROCESS_STEP_CASES_3D = (
    SelfTestCase(
        name='process_steps_release_3d', label='Process steps in 3D: film released from a deformed layer',
        description=f'{_RELEASE_TEXT} P1 tetrahedra.',
        specs=lambda: _release_specs(True), check=_check_release(True), max_wall_time=60.0),
)
