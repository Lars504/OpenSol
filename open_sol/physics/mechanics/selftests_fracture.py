"""Self-tests of cracks (definition.py registers them): a body held on its rim in the exact near field of a mixed-mode
crack, the same body with heated, pre-stressed and loaded material inside the rings (J against K, ring against ring), a
centre crack under tension and under pressure, a crack between two materials, a penny-shaped crack, the refusals."""
import math

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           RefinementSpec, StudySpec)

_PHYSICS = 'structure'
_MM = 1e-3
_YOUNGS, _POISSON = 70e9, 0.3


def _elastic(youngs=_YOUNGS, **more):
    return {'youngs_modulus': youngs, 'poisson_ratio': _POISSON, **more}


def _plane_modulus(plane_stress=False) -> float:
    """E' of the float32 material values."""
    youngs, nu = float32_value(_YOUNGS), float32_value(_POISSON)
    return youngs if plane_stress else youngs / (1.0 - nu ** 2)


def _rectangle(name, x0, y0, x1, y1):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})


def _model(title, size, tip, crack, features, *, start=0.0, cell, fine, growth=1.2, geometry=(), materials=None,
           settings=None):
    """A crack along x from (start, tip y) to tip in a rectangle, P2 on the builtin mesher, graded to `fine` at the
    tip."""
    line = {'x0': start, 'y0': tip[1], 'x1': tip[0], 'y1': tip[1]}
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec('slit', 'line', line), GeometrySpec('tip', 'point', {'x': tip[0], 'y': tip[1]}),
                  *geometry],
        materials=materials or [MaterialSpec('body', properties=_elastic(), selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'solid_mechanics',
                             settings={'discretization': 'quadratic', **(settings or {})},
                             features=[*features, FeatureSpec('crack', 'crack', ['slit'], dict(crack))])],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='nonuniform', dx=cell, max_ratio=growth,
                         mesher='builtin', refinements=[RefinementSpec('tip', fine)])],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


# ---- crack_near_field: the rim [0, 1] mm around the core holds the exact displacement of K_I and K_II (Williams), so
# the field in the core is that near field alone and K does not depend on the size of the body
_SIDE, _RIM = 10.0 * _MM, 1.0 * _MM
_CENTRE = 0.5 * _SIDE
_K_1, _K_2 = 2e6, 1e6                      # Pa m^0.5
_NEAR_TOLERANCE = 0.01                     # P2 without special tip elements: error ~ tip element / ring (uncalibrated)
_CONSISTENCY = 0.015                       # J against K and between the rings (uncalibrated)
_PATCH = (_CENTRE - 2.5 * _MM, _CENTRE + 1.0 * _MM, _CENTRE + 2.5 * _MM, _CENTRE + 2.5 * _MM)   # crosses every ring


def _near_field_text(plane_stress) -> dict:
    """{(half, component): expression of x, y}: theta >= 0 in the upper half, <= 0 in the lower one."""
    youngs, nu = float32_value(_YOUNGS), float32_value(_POISSON)
    kappa = (3.0 - nu) / (1.0 + nu) if plane_stress else 3.0 - 4.0 * nu
    radius = f'hypot(x - {_CENTRE!r}, y - {_CENTRE!r})'
    cos = f'((x - {_CENTRE!r})/{radius})'
    scale = f'sqrt({radius}/(2*pi))*{(1.0 + nu) / youngs!r}'
    result = {}
    for half, sign in (('upper', ''), ('lower', '-')):
        half_cos, half_sin = f'cos(0.5*acos({cos}))', f'({sign}sin(0.5*acos({cos})))'
        result[half] = {
            'u_x': f'{scale}*({_K_1!r}*{half_cos}*({kappa!r} - {cos}) + {_K_2!r}*{half_sin}*({kappa + 2.0!r} + {cos}))',
            'u_y': f'{scale}*({_K_1!r}*{half_sin}*({kappa!r} - {cos}) - {_K_2!r}*{half_cos}*({kappa - 2.0!r} + {cos}))'}
    return result


def _near_field_spec(name, plane_stress, strained):
    low, high = _RIM, _SIDE - _RIM
    rims = {'upper': {'top': (0.0, high, _SIDE, _SIDE), 'left_up': (0.0, _CENTRE, low, _SIDE),
                      'right_up': (high, _CENTRE, _SIDE, _SIDE)},
            'lower': {'bottom': (0.0, 0.0, _SIDE, low), 'left_down': (0.0, 0.0, low, _CENTRE),
                      'right_down': (high, 0.0, _SIDE, _CENTRE)}}
    held = _near_field_text(plane_stress)
    features = [FeatureSpec(half, 'prescribed_displacement_domain', list(parts), held[half])
                for half, parts in rims.items()]
    geometry = [_rectangle(part, *box) for parts in rims.values() for part, box in parts.items()]
    materials = [MaterialSpec('body', properties=_elastic(alpha=1e-5), selection=['all'])]
    if strained:   # the same stiffness, so K stays defined
        geometry.append(_rectangle('patch', *_PATCH))
        materials.append(MaterialSpec('loaded', properties=_elastic(alpha=1e-5, initial_stress_xx=2e7,
                                                                    initial_stress_xy=1e7), selection=['patch']))
        features += [FeatureSpec('heat', 'temperature_change', ['patch'], {'delta_T': 40.0}),
                     FeatureSpec('force', 'body_force', ['patch'], {'f_x': 5e9, 'f_y': -5e9})]
    return _model(f'crack near field, {name}', (_SIDE, _SIDE), (_CENTRE, _CENTRE), {'rings': 5}, features,
                  cell=0.5 * _MM, fine=0.02 * _MM, geometry=geometry, materials=materials,
                  settings={'out_of_plane': 'plane_stress' if plane_stress else 'plane_strain'})


_NEAR_RUNS = {'plane stress': (True, False), 'plane strain, loaded': (False, True),
              'plane stress, loaded': (True, True)}


def _check_near_field(results_by_name):
    checks = SubChecks()
    size = math.hypot(_K_1, _K_2)
    for name, results in results_by_name.items():
        plane_stress, strained = _NEAR_RUNS[name]
        found = results.result(_PHYSICS, 'crack')
        # J knows the explicit terms of W, the interaction integral its own: only right ones make both agree
        checks.add_error(f'{name}: rings', found['J_spread'], _CONSISTENCY)
        checks.add_error(f'{name}: J against K', abs(found['K_to_J'] - 1.0), _CONSISTENCY, value=found['K_to_J'])
        if strained:
            change = math.hypot(found['K_I'] - _K_1, found['K_II'] - _K_2) / size
            checks.add_bound(f'{name}: the loads matter', change, 0.05, at_least=True)
            continue
        checks.add_error(f'{name}: K_I', abs(found['K_I'] - _K_1) / size, _NEAR_TOLERANCE, value=found['K_I'])
        checks.add_error(f'{name}: K_II', abs(found['K_II'] - _K_2) / size, _NEAR_TOLERANCE, value=found['K_II'])
        checks.add_relative(f'{name}: J', found['J'], size ** 2 / _plane_modulus(plane_stress),
                            2.0 * _NEAR_TOLERANCE)
    return checks.result()


# ---- crack_centre_panel: half of a panel of width 2 b with a crack 2 a, x_lo the symmetry plane through its mouth.
# K_I = s sqrt(pi a) sqrt(sec(pi a / 2 b)) (Feddersen; within 0.3 % for a / b < 0.7). Uniform tension with its lateral
# contraction solves the uncracked panel on the same rollers, so the pressure p = s alone gives the same K.
_HALF_WIDTH, _HALF_CRACK, _STRESS = 10.0 * _MM, 2.5 * _MM, 50e6
_PANEL_TOLERANCE = 0.01                    # formula 0.3 %, finite length and mesh (uncalibrated)
_SUPERPOSITION = 2e-3                      # quadrature of the near field on the rings (uncalibrated)


def _panel_spec(name):
    pulled = name == 'tension'
    features = [FeatureSpec('middle', 'roller', ['x_lo']), FeatureSpec('foot', 'roller', ['y_lo'])]
    if pulled:
        features.append(FeatureSpec('pull', 'boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': _STRESS}))
    return _model(f'centre crack under {name}', (_HALF_WIDTH, 4.0 * _HALF_WIDTH), (_HALF_CRACK, 2.0 * _HALF_WIDTH),
                  {'pressure': 0.0 if pulled else _STRESS, 'critical_energy': 100.0}, features, cell=_MM,
                  fine=0.02 * _MM)


def _bond_spec():
    """An edge crack along the boundary of two materials: J alone, its rings cross that boundary."""
    size = (_HALF_WIDTH, 2.0 * _HALF_WIDTH)
    materials = [MaterialSpec('body', properties=_elastic(alpha=3e-6), selection=['all']),
                 MaterialSpec('stiff', properties=_elastic(3.0 * _YOUNGS, alpha=1e-5), selection=['block'])]
    features = [FeatureSpec('foot', 'fixed', ['y_lo']), FeatureSpec('heat', 'temperature_change', ['all'],
                                                                    {'delta_T': 20.0}),
                FeatureSpec('pull', 'boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': _STRESS})]
    return _model('crack between two materials', size, (0.4 * size[0], 0.5 * size[1]),
                  {'results': 'energy_release_rate'}, features, cell=_MM, fine=0.02 * _MM,
                  geometry=[_rectangle('block', 0.0, 0.5 * size[1], *size)], materials=materials)


def _panel_specs():
    return {'tension': _panel_spec('tension'), 'pressure': _panel_spec('pressure'), 'bond': _bond_spec()}


def _check_panel(results_by_name):
    checks = SubChecks()
    expected = (_STRESS * math.sqrt(math.pi * _HALF_CRACK)
                / math.sqrt(math.cos(0.5 * math.pi * _HALF_CRACK / _HALF_WIDTH)))
    found = {name: results.result(_PHYSICS, 'crack') for name, results in results_by_name.items()}
    for name in ('tension', 'pressure'):
        table = found[name]
        checks.add_relative(f'{name}: K_I', table['K_I'], expected, _PANEL_TOLERANCE)
        checks.add_error(f'{name}: K_II', abs(table['K_II']) / expected, _PANEL_TOLERANCE)
        checks.add_error(f'{name}: J against K', abs(table['K_to_J'] - 1.0), _CONSISTENCY, value=table['K_to_J'])
        checks.add_relative(f'{name}: J / G_c', table['J_to_critical'], table['J'] / 100.0, 1e-6)
        checks.add(f'{name}: open', table['opening_min'] >= 0.0 and not table['warnings'], table['warnings'])
    checks.add_relative('pressure as tension: K_I', found['pressure']['K_I'], found['tension']['K_I'], _SUPERPOSITION)
    checks.add_relative('pressure as tension: J', found['pressure']['J'], found['tension']['J'], 2.0 * _SUPERPOSITION)
    checks.add('two materials: J > 0', found['bond']['J'] > 0.0, found['bond']['J'])
    checks.add_error('two materials: rings', found['bond']['J_spread'], _CONSISTENCY)
    return checks.result(expected=expected)


# ---- crack_penny: a disc-shaped crack of radius a under the pressure p in a cylinder of radius and half height 10 a.
# Sneddon: K_I = 2 p sqrt(a / pi), J = K_I^2 (1 - nu^2) / E, opening 8 (1 - nu^2) p a / (pi E) in the middle
_PENNY, _PENNY_PRESSURE = 1.0 * _MM, 50e6
_PENNY_TOLERANCE = 0.02                    # the finite cylinder ~ (a / b)^3 ~ 1e-3, mesh (uncalibrated)


def _penny_specs():
    features = [FeatureSpec('foot', 'roller', ['y_lo'])]
    crack = {'pressure': _PENNY_PRESSURE, 'results': 'energy_release_rate'}
    return {'penny': _model('penny-shaped crack', (10.0 * _PENNY, 20.0 * _PENNY), (_PENNY, 10.0 * _PENNY), crack,
                            features, cell=_PENNY, fine=0.02 * _PENNY, settings={'geometry': 'axisymmetric'})}


def _check_penny(results_by_name):
    checks = SubChecks()
    found = results_by_name['penny'].result(_PHYSICS, 'crack')
    modulus = _plane_modulus()
    checks.add_relative('J', found['J'], 4.0 * _PENNY_PRESSURE ** 2 * _PENNY / (math.pi * modulus), _PENNY_TOLERANCE)
    checks.add_error('rings', found['J_spread'], _CONSISTENCY)
    checks.add_relative('opening', found['opening_max'], 8.0 * _PENNY_PRESSURE * _PENNY / (math.pi * modulus),
                        _PENNY_TOLERANCE)
    return checks.result()


# ---- crack_refusals: builds that must fail, on a coarse mesh
def _refusals():
    """{name: (spec, words of the expected error)}."""
    def spec(crack=None, tip=(0.5, 0.5), **more):
        features = [FeatureSpec('ends', 'fixed', ['y_lo', 'y_hi'])]
        point = (tip[0] * _SIDE, tip[1] * _SIDE)
        return _model('crack refusals', (_SIDE, _SIDE), point, crack or {}, features, cell=0.1 * _SIDE,
                      fine=0.02 * _SIDE, growth=1.3, **more)
    two = {'geometry': [_rectangle('block', 0.0, 0.0, _SIDE, 0.5 * _SIDE)],
           'materials': [MaterialSpec('body', properties=_elastic(), selection=['all']),
                         MaterialSpec('stiff', properties=_elastic(3.0 * _YOUNGS), selection=['block'])]}
    return {'radius beyond the surface': (spec({'radius': 0.6 * _SIDE}), 'the contour radius'),
            'K between two materials': (spec(**two), 'a boundary between two materials'),
            'no tip': (spec(tip=(1.0, 0.5)), 'no tip inside'),
            'on the surface': (spec(tip=(0.5, 0.0)), 'on the surface of the solid'),
            'K of a ring-shaped crack': (spec(settings={'geometry': 'axisymmetric'}), 'planar only')}


def _check_refusals(_):
    from ...model.builder import ModelError, build
    checks = SubChecks()
    for name, (spec, phrase) in _refusals().items():
        try:
            build(spec)
        except (ModelError, ValueError) as exc:
            checks.add(name, phrase in str(exc), str(exc))
        else:
            checks.add(name, False, 'nothing raised')
    return checks.result()


FRACTURE_CASES = (
    SelfTestCase(
        'crack_near_field', 'Crack: exact mixed-mode near field',
        'A square whose rim is held in the Williams field of K_I and K_II around a crack tip at its centre (P2 '
        f'triangles): K_I, K_II and J = (K_I^2 + K_II^2) / E\' ({_NEAR_TOLERANCE:g}, uncalibrated). With a heated, '
        'pre-stressed patch under a body force across the rings J and K must still agree with each other and between '
        'the rings, which only their explicit strain, stress and force terms make them do.',
        lambda: {name: _near_field_spec(name, *run) for name, run in _NEAR_RUNS.items()}, _check_near_field,
        max_wall_time=60.0),
    SelfTestCase(
        'crack_centre_panel', 'Crack: centre crack under tension and pressure, interface crack',
        'Half of a panel with a centre crack: K_I under tension against sigma sqrt(pi a) sqrt(sec(pi a / 2 b)) '
        f'({_PANEL_TOLERANCE:g}, uncalibrated) and equal to that of a pressure of the same size on the faces; a heated '
        'crack between two materials: J alike on every ring.',
        _panel_specs, _check_panel, max_wall_time=60.0),
    SelfTestCase(
        'crack_penny', 'Crack: penny-shaped crack under pressure',
        'Axisymmetric solid with a disc-shaped crack: J = 4 (1 - nu^2) p^2 a / (pi E) and the opening in the middle '
        f'against Sneddon ({_PENNY_TOLERANCE:g}, uncalibrated; cylinder 10 crack radii wide).',
        _penny_specs, _check_penny, max_wall_time=60.0),
    SelfTestCase(
        'crack_refusals', 'Crack: refusals',
        'Builds that must fail: a ring beyond the surface, stress intensity factors between two materials and in an '
        'axisymmetric solid, a crack without a tip, a crack on the surface of the solid.',
        no_runs, _check_refusals, max_wall_time=60.0),
)
