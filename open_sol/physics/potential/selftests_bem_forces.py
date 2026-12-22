"""Self-tests of the force_calculation of electrostatics_bem (forces_bem over fem.bem_forces): single panel pairs of
every near tier on segments, triangles and ring panels (a closed form, action = reaction); two spheres (triangles with
direct and H-matrix sums, rings) against the bispherical series; and four small models against closed forms: a wire
above the ground plane; the upper half of an eccentric capacitor filled with a dielectric (a body in a medium other than
the background, joined with its image over a symmetry plane); a charged bead and a dielectric ball in a dielectric
liquid (a neutral dielectric body, axisymmetric); two charged cubes on tetrahedra, cut by a symmetry plane. Registered
by definition_bem.register."""
import math

import numpy as np

from ...core.constants import AXISYMMETRIC, EPS0, GEOMETRY_SETTING, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_bem import (_ACA_FACTOR, _RADIUS, PHYSICS, TYPE_NAME, _ball_corners, _meridian, _rings,
                            _two_sphere_series, _union)

# ---- panel pairs (uniform charge 1 per panel, unit kernel) ----
_FACING_GAP = 0.5                  # x the length: two facing segments (tier 'touch')
_FACING_TOLERANCE = 1e-6           # 32 Gauss points of a function smooth over the gap x the analytic inner field
_PAIR_GAPS = (0.5, 2.0, 4.0)       # x the panel size: tiers 'touch', 'near', 'middle'
_PAIR_TOLERANCE = 3e-3             # force on A + force on B, of either: outer and inner rule trade places

# ---- two equal spheres, one at 1 V, one at 0 V ----
_SEPARATION = 3.0                  # x the radius, centre distance
_SPHERES_TOLERANCE = 5e-2          # flat panels: the force ~ radius^3, three times their radius error
_RING_CHORDS = 48                  # per meridian
_RINGS_TOLERANCE = 1e-2

# ---- models ----
_A = 1e-3                          # m, wire radius
_ELEMENT = 2e-4                    # m, planar triangles (curved P2 circle edges, panel_refinement 1: ~0.1 mm chords)
_HEIGHT = 2.0                      # x a, wire axis above the ground plane
_GROUND_Y = 1e-3                   # m
_GROUND_WINDOW = (6e-3, 5e-3)      # m
_GROUND_TOLERANCE = 1e-2
_SHELL = (3e-3, 3.5e-3)            # m, inner and outer radius of the eccentric capacitor's shell
_ECCENTRICITY = 1.75e-3            # m: a 0.25 mm gap, 2.5 chords (tier 'near')
_FILL_EPS = 4.0                    # inside the shell; the background is vacuum
_ECCENTRIC_WINDOW = (8e-3, 4e-3)   # m, the upper half (symmetry on y_lo)
_REFERENCE_Y = 2e-3                # m, torque reference above the mirror plane
_ECCENTRIC_TOLERANCE = 2e-2        # chords inscribed in both circles widen the gap by ~0.4 %, the force ~ gap^-1.5
_SYMMETRY = 1e-12                  # components the image cancels, of the force
_BALL, _BEAD = 0.1, 0.025          # m, radii of the dielectric ball and the conducting bead
_BALL_Z, _DISTANCE = 0.15, 0.25    # m, ball centre, centre distance
_LIQUID_EPS, _BALL_EPS = 2.0, 8.0
_CHARGE = 1e-11                    # C on the bead
_BALL_WINDOW = (0.15, 0.5)         # m, (r, z)
_BALL_ELEMENT = 0.01               # m
_BALL_TOLERANCE = 1e-2             # chords 0.05 of the ball's radius; the bead as a point charge ~ 5e-4
_BALL_SERIES = 60                  # terms ~ (ball radius / distance)^(2 n) = 0.16^n
_REACTION = 1e-9                   # bead + ball: far pairs only, antisymmetric to round-off
_CUBE = 2e-3                       # m, edge of the two charged cubes
_CUBE_DISTANCE = 5.0               # x the edge
_CUBE_BOX = (7.0, 1.0, 2.0)        # x the edge, the half y > 0 (symmetry on y_lo)
_CUBE_CHARGES = (1e-12, 2e-12)     # C, whole cubes
_CUBE_TOLERANCE = 3e-2             # point charges: the cubes polarise each other, ~4 (a / d)^3 = 1 % for a = 0.66 edge


def _pair_force(first, second, axisymmetric=False) -> tuple:
    """(force, moment) of one uniformly charged panel in the field of another (corners (k, d))."""
    from ...fem.bem_forces import interaction
    from ...fem.bem_laplace import laplace_panels
    body, outside = (laplace_panels(np.asarray(corners, dtype=np.float64)[None], axisymmetric)
                     for corners in (first, second))
    return interaction(body, np.ones(1), outside, np.ones(1))


def _check_pairs(_):
    """Facing segments: int int g / (g^2 + (x - y)^2) dx dy = 2 L atan(L / g) - g ln(1 + L^2 / g^2), moment about the
    lower left corner force x L / 2; F_AB = -F_BA for unequal panels at every near tier (rings: the axial force)."""
    checks = SubChecks()
    gap = _FACING_GAP
    force, moment = _pair_force([[0.0, gap], [1.0, gap]], [[0.0, 0.0], [1.0, 0.0]])
    expected = 2.0 * math.atan(1.0 / gap) - gap * math.log1p(1.0 / gap ** 2)
    checks.add_relative('facing segments force', force[1], expected, _FACING_TOLERANCE)
    checks.add_error('facing segments shear', abs(force[0]) / expected, _FACING_TOLERANCE)
    checks.add_relative('facing segments moment', moment[2], 0.5 * expected, _FACING_TOLERANCE)
    for gap in _PAIR_GAPS:
        shapes = {'segments': ([[0.0, 0.0], [1.0, 0.0]], [[0.2, gap], [0.9, gap + 0.1]], False),
                  'triangles': ([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.4, 0.9, 0.0]],
                                [[0.2, 0.1, gap], [0.9, 0.2, gap], [0.6, 0.8, gap + 0.1]], False),
                  'rings': ([[5.0, 0.0], [6.0, 0.0]], [[5.2, gap], [5.9, gap + 0.1]], True)}
        for name, (first, second, axisymmetric) in shapes.items():
            action = _pair_force(first, second, axisymmetric)[0]
            reaction = _pair_force(second, first, axisymmetric)[0]
            if axisymmetric:
                action, reaction = action[1:], reaction[1:]
            checks.add_error(f'{name} at {gap:g}: action = reaction',
                             float(np.linalg.norm(action + reaction) / np.linalg.norm(action)), _PAIR_TOLERANCE,
                             value=action.tolist())
    return checks.result()


def _check_spheres(_):
    """Sphere 1 at 0 V beside sphere 0 at 1 V: the pull dC_11 / dd / 2 of the bispherical series."""
    from ...fem.bem_forces import interaction, outside_panels, select_panels
    from .solver_bem import ACA_TOLERANCE, conductor_columns
    checks = SubChecks()
    distance, step = _SEPARATION * _RADIUS, 1e-4 * _RADIUS
    expected = 0.5 * (_two_sphere_series(_RADIUS, distance + step, EPS0)[0]
                      - _two_sphere_series(_RADIUS, distance - step, EPS0)[0]) / (2.0 * step)
    scale = 1.0 / (4.0 * math.pi * EPS0)
    corners, shift = _ball_corners()[1], np.array([distance, 0.0, 0.0])
    cases = {'triangles': (_union([corners, corners + shift]), 0, _SPHERES_TOLERANCE),
             'rings': (_rings([_meridian(centre, _RADIUS, _RING_CHORDS) for centre in (0.0, distance)]), 1,
                       _RINGS_TOLERANCE)}
    for name, ((panels, owner), axis, tolerance) in cases.items():
        density, own = conductor_columns(panels, owner, 2, EPS0)[0][:, 0], owner == 1
        pair = (select_panels(panels, own), density[own], *outside_panels(panels, density, own))
        force = scale * interaction(*pair)[0]
        checks.add_relative(f'{name}: force', force[axis], expected, tolerance)
        if name == 'triangles':
            fast = scale * interaction(*pair, tolerance=ACA_TOLERANCE)[0]
            checks.add_error('triangles: H-matrix field sums', float(np.max(np.abs(fast - force))) / abs(expected),
                             _ACA_FACTOR * ACA_TOLERANCE)
    return checks.result()


def _force_values(*features, suffixes=('force_x', 'force_y', 'torque_z')) -> list:
    """DerivedValueSpecs '<feature>_<suffix>' of the force_calculation scalars of `features`."""
    return [DerivedValueSpec(f'{feature}_{suffix}', f'{PHYSICS}_{feature}_{suffix}', operation='expression')
            for feature in features for suffix in suffixes]


def _model(title, window, element, geometry, features, settings, materials=(), forces=(), suffixes=None):
    return ModelSpec(
        title=title, domain=DomainSpec(**dict(zip(('size_x', 'size_y', 'size_z'), window))), geometry=geometry,
        materials=list(materials),
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME,
                             settings={'panel_refinement': 1, 'field_output': False, **settings}, features=features)],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if len(window) == 3 else TRIANGLE_MESH, mode='uniform',
                         dx=element, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=_force_values(*forces, **({} if suffixes is None else {'suffixes': suffixes})))


def _circle(name, x, y, radius):
    return GeometrySpec(name, 'circle', {'cx': x, 'cy': y, 'r': radius})


def _ground_spec():
    features = [FeatureSpec('wire', 'conductor', ['core'], {'drive': 'voltage', 'voltage': 1.0}),
                FeatureSpec('pull', 'force_calculation', ['core'])]
    return _model('Self-test: electrostatics BEM, force on a wire above the ground plane', _GROUND_WINDOW, _ELEMENT,
                  [_circle('core', 0.5 * _GROUND_WINDOW[0], _GROUND_Y + _HEIGHT * _A, _A)], features,
                  {'ground_plane': True, 'ground_position': _GROUND_Y}, forces=('pull',))


def _eccentric_spec():
    centre, (inner, outer) = 0.5 * _ECCENTRIC_WINDOW[0], _SHELL
    geometry = [_circle('cavity', centre, 0.0, inner), _circle('can', centre, 0.0, outer),
                _circle('filling', centre, 0.0, inner), _circle('core', centre + _ECCENTRICITY, 0.0, _A),
                GeometrySpec('shell', 'difference', {'base': 'can', 'subtract': ['cavity']})]
    features = [FeatureSpec('wire', 'conductor', ['core'], {'drive': 'voltage', 'voltage': 1.0}),
                FeatureSpec('screen', 'conductor', ['shell'], {'drive': 'voltage', 'voltage': 0.0}),
                FeatureSpec('mirror', 'symmetry', ['y_lo']),
                FeatureSpec('pull', 'force_calculation', ['core'], {'reference_x': centre,
                                                                    'reference_y': _REFERENCE_Y})]
    return _model('Self-test: electrostatics BEM, force in a filled eccentric capacitor', _ECCENTRIC_WINDOW, _ELEMENT,
                  geometry, features, {'dielectrics': 'materials'},
                  [MaterialSpec('fill', properties={'eps_dc': _FILL_EPS}, selection=['filling'])], ('pull',))


def _ball_spec():
    features = [FeatureSpec('charged', 'conductor', ['bead'], {'drive': 'charge', 'charge': _CHARGE}),
                FeatureSpec('on_bead', 'force_calculation', ['bead']),
                FeatureSpec('on_ball', 'force_calculation', ['ball'])]
    materials = [MaterialSpec('liquid', properties={'eps_dc': _LIQUID_EPS}, selection=['all']),
                 MaterialSpec('solid', properties={'eps_dc': _BALL_EPS}, selection=['ball'])]
    return _model('Self-test: electrostatics BEM, charged bead and dielectric ball in a liquid', _BALL_WINDOW,
                  _BALL_ELEMENT, [_circle('ball', 0.0, _BALL_Z, _BALL),
                                  _circle('bead', 0.0, _BALL_Z + _DISTANCE, _BEAD)], features,
                  {GEOMETRY_SETTING: AXISYMMETRIC, 'dielectrics': 'materials', 'eps_r': _LIQUID_EPS}, materials,
                  ('on_bead', 'on_ball'), ('force_z',))


def _cubes_spec():
    window = [factor * _CUBE for factor in _CUBE_BOX]
    geometry, features = [], [FeatureSpec('mirror', 'symmetry', ['y_lo'])]
    for index, charge in enumerate(_CUBE_CHARGES):
        x0 = (0.5 + index * _CUBE_DISTANCE) * _CUBE
        geometry.append(GeometrySpec(f'cube{index}', 'box', {'x0': x0, 'y0': 0.0, 'z0': 0.5 * _CUBE, 'x1': x0 + _CUBE,
                                                             'y1': 0.5 * _CUBE, 'z1': 1.5 * _CUBE}))
        features += [FeatureSpec(f'charge{index}', 'conductor', [f'cube{index}'],
                                 {'drive': 'charge', 'charge': charge}),
                     FeatureSpec(f'on{index}', 'force_calculation', [f'cube{index}'])]
    return _model('Self-test: electrostatics BEM, two charged cubes', window, 0.5 * _CUBE, geometry, features, {},
                  forces=('on0', 'on1'), suffixes=('force_x', 'force_y', 'force_z', 'torque_y'))


def _check_models(results_by_name):
    """Ground: -V^2 / 2 dC' / dh, C' = 2 pi eps0 / acosh(h / a). Eccentric: V^2 / 2 dC' / de toward the near wall, C' =
    2 pi eps / acosh(w), w = (a^2 + b^2 - e^2) / (2 a b). Ball: the point charge q at distance d from a dielectric ball,
    k = eps_ball / eps_liquid, F = -q^2 / (4 pi eps0 eps_liquid) sum (k - 1) n (n + 1) / ((k + 1) n + 1) R^(2 n + 1) /
    d^(2 n + 3), and the opposite force on the ball. Cubes: Coulomb's law between their centres, the torque about the
    origin, the opposite force and torque on the other cube."""
    checks = SubChecks()
    derived = {name: {key: float(value) for key, value in results.summary()['derived'].items()}
               for name, results in results_by_name.items()}
    ground = derived['ground']
    pull = -math.pi * EPS0 / (_A * math.acosh(_HEIGHT) ** 2 * math.sqrt(_HEIGHT ** 2 - 1.0))
    checks.add_relative('wire above ground: force', ground['pull_force_y'], pull, _GROUND_TOLERANCE)
    checks.add_error('wire above ground: shear', abs(ground['pull_force_x'] / pull), _GROUND_TOLERANCE)
    checks.add_relative('wire above ground: torque about the origin', ground['pull_torque_z'],
                        0.5 * _GROUND_WINDOW[0] * pull, _GROUND_TOLERANCE)
    eccentric, inner = derived['eccentric'], _SHELL[0]
    w = (_A ** 2 + inner ** 2 - _ECCENTRICITY ** 2) / (2.0 * _A * inner)
    pull = (math.pi * EPS0 * _FILL_EPS * _ECCENTRICITY
            / (_A * inner * math.acosh(w) ** 2 * math.sqrt(w * w - 1.0)))
    checks.add_relative('eccentric wire: force', eccentric['pull_force_x'], pull, _ECCENTRIC_TOLERANCE)
    checks.add_error('eccentric wire: force across the mirror plane', abs(eccentric['pull_force_y'] / pull), _SYMMETRY)
    checks.add_relative('eccentric wire: torque', eccentric['pull_torque_z'], _REFERENCE_Y * pull,
                        _ECCENTRIC_TOLERANCE)
    ball, ratio = derived['ball'], _BALL_EPS / _LIQUID_EPS
    n = np.arange(1, _BALL_SERIES + 1)
    terms = ((ratio - 1.0) * n * (n + 1) / ((ratio + 1.0) * n + 1.0) * (_BALL / _DISTANCE) ** (2 * n + 1)
             / _DISTANCE ** 2)
    pull = -_CHARGE ** 2 / (4.0 * math.pi * EPS0 * _LIQUID_EPS) * float(np.sum(terms))
    checks.add_relative('bead beside the ball: force', ball['on_bead_force_z'], pull, _BALL_TOLERANCE)
    checks.add_error('bead and ball: action = reaction',
                     abs((ball['on_bead_force_z'] + ball['on_ball_force_z']) / pull), _REACTION)
    cubes = derived['cubes']
    push = -_CUBE_CHARGES[0] * _CUBE_CHARGES[1] / (4.0 * math.pi * EPS0 * (_CUBE_DISTANCE * _CUBE) ** 2)
    checks.add_relative('cubes: force', cubes['on0_force_x'], push, _CUBE_TOLERANCE)
    checks.add_relative('cubes: torque about the origin', cubes['on0_torque_y'], _CUBE * push, _CUBE_TOLERANCE)
    checks.add_error('cubes: force across the mirror plane', abs(cubes['on0_force_y'] / push), _SYMMETRY)
    for suffix, scale in (('force_x', push), ('force_z', push), ('torque_y', _CUBE * push)):
        checks.add_error(f'cubes: action = reaction {suffix}',
                         abs((cubes[f'on0_{suffix}'] + cubes[f'on1_{suffix}']) / scale), _REACTION)
    return checks.result()


BEM_FORCE_SELFTEST_CASES = (
    SelfTestCase(
        name='electrostatics_bem_force_panel_pairs',
        label='Electrostatics BEM: force between single panels at every near tier',
        description=('CPU, no mesh, no solve: fem.bem_forces.interaction of one uniformly charged panel with another. '
                     f'Two facing unit segments at a gap of {_FACING_GAP:g}: force 2 atan(1 / g) - g ln(1 + 1 / g^2) '
                     f'and its moment within {_FACING_TOLERANCE:g}. Unequal segments, triangles and ring panels at '
                     f"{', '.join(f'{gap:g}' for gap in _PAIR_GAPS)} panel sizes: the force on the one equals minus "
                     f'the force on the other within {_PAIR_TOLERANCE:g} (rings: the axial force). error = number of '
                     'failed sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_pairs, backends=('cpu',)),
    SelfTestCase(
        name='electrostatics_bem_force_spheres',
        label='Electrostatics BEM: force between two spheres on triangles and rings',
        description=(f'CPU, no mesh: two spheres {_SEPARATION:g} radii apart at 1 V and 0 V, solved densely on flat '
                     f'triangles (768 per sphere) and on {_RING_CHORDS} ring panels per sphere; '
                     'fem.bem_forces.interaction against dC_11 / dd / 2 of the bispherical series within '
                     f'{_SPHERES_TOLERANCE:g} / {_RINGS_TOLERANCE:g}, the H-matrix field sums within '
                     f'{_ACA_FACTOR:g} x the ACA tolerance of the direct ones. error = number of failed sub-checks, '
                     'tolerance 0.'),
        specs=lambda: {}, check=_check_spheres, backends=('cpu',)),
    SelfTestCase(
        name='electrostatics_bem_force_models',
        label='Electrostatics BEM: force over a ground plane, in a filled capacitor, on a dielectric ball, on cubes',
        description=('Four stationary electrostatics_bem models on built-in meshes (panel_refinement 1, no field '
                     f'output), force_calculation against closed forms. A wire a = 1 mm, axis {_HEIGHT:g} a above the '
                     f'ground plane: force and torque within {_GROUND_TOLERANCE:g}. The upper half of an eccentric '
                     f'capacitor (a = 1, b = {_SHELL[0] * 1e3:g} mm, offset {_ECCENTRICITY * 1e3:g} mm) filled with '
                     f"eps {_FILL_EPS:g} in a vacuum background, symmetry on y_lo (dielectrics 'materials'): the pull "
                     'of the whole wire toward the near wall and its torque about a point off the mirror plane within '
                     f'{_ECCENTRIC_TOLERANCE:g}, no force across the plane. Axisymmetric: a bead of charge '
                     f'{_CHARGE:g} C beside a dielectric ball (eps {_BALL_EPS:g}, radius {_BALL:g} m, distance '
                     f'{_DISTANCE:g} m) in a liquid of eps {_LIQUID_EPS:g}: the series of a point charge within '
                     f'{_BALL_TOLERANCE:g}, the opposite force on the ball within {_REACTION:g}. '
                     f'Tetrahedra: two charged cubes {_CUBE_DISTANCE:g} edges apart, cut by a symmetry plane: the '
                     f"force and torque of Coulomb's law within {_CUBE_TOLERANCE:g}, opposite on the two within "
                     f'{_REACTION:g}. error = number of failed sub-checks, tolerance 0.'),
        specs=lambda: {'ground': _ground_spec(), 'eccentric': _eccentric_spec(), 'ball': _ball_spec(),
                       'cubes': _cubes_spec()},
        check=_check_models, backends=('cpu',)),
)
