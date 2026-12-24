"""Self-test of the pressure along the normal and of supports on drawn outlines of the linear 2D solid (boundary_load,
displacement and fixed on objects; edge_pressure.py): Lame's thick cylinder and thick sphere, uniform stress states."""
import math

import numpy as np

from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, ParameterSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec, SweepSpec)
from .selftests import SOLID_TYPE_NAME, _elastic, _reaction

_SOLID = 'solid'
_ELASTIC = (200e9, 0.3)                    # E [Pa], nu
_MM = 1e-3
_RADII = (10.0 * _MM, 20.0 * _MM)          # inner a, outer b
_INSIDE, _OUTSIDE = 80e6, 30e6             # Pa on the wall of the hole and on the outer circle
_ANGLE = math.radians(37.0)                # of the probe at the hole wall
_LAME_CELL = 2.5 * _MM
_LAME_TOLERANCE = 1e-3                     # P2 on curved edges at a / 4 (discretisation)
_FORCE_TOLERANCE = 1e-6                    # int n ds over an arc is exact on P2 edges; float32 probes
_EXACT = 1e-6                              # linear displacement, float32 material values
_STRIP = (12.0 * _MM, 6.0 * _MM)           # length between the two void ends, height
_END = 3.0 * _MM                           # length of each void end
_INSERT = (1.5 * _MM, 4.5 * _MM)           # y of a solid insert on the held end


def _model(title, size, geometry, materials, features, cell, settings, study, parameters=(), kind=TRIANGLE_MESH):
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=geometry,
        parameters=list(parameters), materials=materials,
        physics=[PhysicsSpec(_SOLID, SOLID_TYPE_NAME, settings=settings, features=features)],
        mesh=MeshSpec(name='mesh', kind=kind, mode='uniform', dx=cell),
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study)


def _lame_spec(sphere):
    """A quarter section of the thick cylinder (plane strain, both pressures, the inner one swept on one build) or of
    the thick sphere (axisymmetric about x = 0, the inner pressure ramped in time)."""
    inner, outer = _RADII
    circles = [GeometrySpec(name, 'circle', {'cx': 0.0, 'cy': 0.0, 'r': radius})
               for name, radius in (('body', outer), ('hole', inner))]
    point = GeometrySpec('p', 'point', {'x': inner * math.cos(_ANGLE), 'y': inner * math.sin(_ANGLE)})
    held = ['y_lo'] if sphere else ['x_lo', 'y_lo']
    features = [FeatureSpec(f'hold_{face}', 'roller', [face]) for face in held]
    features += [FeatureSpec('inside', 'boundary_load', ['hole'],
                             {'t_y': 0.0, 'pressure': f'{_INSIDE!r}*t' if sphere else 'p_in'}),
                 FeatureSpec('outside', 'boundary_load', ['body'], {'t_y': 0.0, 'pressure': _OUTSIDE})]
    features += [FeatureSpec(f'probe_{name}', 'solid_probe', ['p'], {'component': name}) for name in ('u_x', 'u_y')]
    if sphere:   # inertia is negligible at 1 kg/m^3 over 1 s: the ramp is followed quasi-statically
        settings = {'geometry': 'axisymmetric', 'time_integration': 'generalized_alpha', 'rho_infinity': 0.0,
                    'time_step': 0.25, 'initial_state': 'static_equilibrium'}
        study, parameters = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 1.0}), ()
    else:
        settings = {}
        study = StudySpec(type=STATIONARY_STUDY, sweep=SweepSpec('p_in', [0.0, _INSIDE], reuse_build=True))
        parameters = (ParameterSpec('p_in', _INSIDE),)
    return _model('thick sphere under pressure' if sphere else 'thick cylinder under pressure', (outer, outer),
                  [*circles, point], [MaterialSpec('wall', properties=_elastic(*_ELASTIC, rho=1.0), selection=['body']),
                                      MaterialSpec('void', properties={'youngs_modulus': 0.0}, selection=['hole'])],
                  features, _LAME_CELL, settings, study, parameters)


def _strip_spec(kind):
    """A strip between two void ends: triangles hold u_x on the outline of the left end and press on that of the right
    one; the tensor mesh takes the same strip on outer faces. The pressure of y_hi acts on both. The pressure on the
    solid insert at the held end acts only where it borders the void: on held dofs, so only the reaction feels it."""
    length, height = _STRIP
    bottom = FeatureSpec('bottom', 'roller', ['y_lo'])
    top = FeatureSpec('top', 'boundary_load', ['y_hi'], {'t_y': 0.0, 'pressure': _OUTSIDE})
    if kind == TENSOR_MESH:
        size, geometry = (length, height), []
        materials = [MaterialSpec('strip', properties=_elastic(*_ELASTIC), selection=['all'])]
        features = [bottom, FeatureSpec('left_hold', 'roller', ['x_lo']), top,
                    FeatureSpec('push', 'boundary_load', ['x_hi'], {'t_y': 0.0, 'pressure': _INSIDE})]
    else:
        size = (length + 2.0 * _END, height)
        geometry = [GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x0 + _END, 'y1': height})
                    for name, x0 in (('left', 0.0), ('right', _END + length))]
        geometry.append(GeometrySpec('insert', 'rectangle', {'x0': _END, 'y0': _INSERT[0], 'x1': 2.0 * _END,
                                                             'y1': _INSERT[1]}))
        materials = [MaterialSpec('strip', properties=_elastic(*_ELASTIC), selection=['all']),
                     MaterialSpec('void', properties={'youngs_modulus': 0.0}, selection=['left', 'right'])]
        features = [bottom, FeatureSpec('left_hold', 'displacement', ['left'], {'u_x': 0.0}), top,
                    FeatureSpec('push', 'boundary_load', ['right'], {'t_y': 0.0, 'pressure': _INSIDE}),
                    FeatureSpec('on_insert', 'boundary_load', ['insert'], {'t_y': 0.0, 'pressure': _INSIDE})]
    return _model(f'pressed strip on {kind}', size, geometry, materials, features, 1.5 * _MM,
                  {'discretization': 'linear'}, StudySpec(type=STATIONARY_STUDY), kind=kind)


# Outlines cut by a mirror plane or the axis: a disc in a clamped block under a traction on its outline, half against
# full; a disc (sphere) held on its outline under a body force b along y (z): with a guess u = c (R^2 - r^2) e the
# Navier equation gives c = b / (2 lambda + 6 mu), sphere b / (2 lambda + 8 mu); held on the cut too, its centre
# would stay at 0.
_DISC, _BLOCK = 4.0 * _MM, (10.0 * _MM, 16.0 * _MM)   # radius; half width and height of the block
_SHEAR, _BODY_FORCE = 50e6, 1e10                      # Pa on the outline, N/m^3
_CUT_CELL = 2.0 * _MM
_CUT_TOLERANCE, _CENTRE_TOLERANCE = 1e-3, 1e-5        # discretisation (the solution of the discs is quadratic)


def _disc_block_spec(full):
    """The load stands before the mirror plane in the feature list: the outline is cut whatever the order."""
    centre = _BLOCK[0] if full else 0.0
    features = [FeatureSpec('drag', 'boundary_load', ['disc'], {'t_x': 0.0, 't_y': _SHEAR}),
                FeatureSpec('floor', 'fixed', ['y_lo'])]
    if not full:
        features.append(FeatureSpec('mirror', 'symmetry', ['x_lo']))
    features += [FeatureSpec(name, 'solid_probe', [name], {'component': 'u_y'}) for name in ('middle', 'above')]
    geometry = [GeometrySpec('disc', 'circle', {'cx': centre, 'cy': 0.5 * _BLOCK[1], 'r': _DISC})]
    geometry += [GeometrySpec(name, 'point', {'x': centre, 'y': height * _BLOCK[1]})
                 for name, height in (('middle', 0.5), ('above', 0.9))]
    return _model('disc dragged in a block', (_BLOCK[0] * (2.0 if full else 1.0), _BLOCK[1]), geometry,
                  [MaterialSpec('block', properties=_elastic(*_ELASTIC), selection=['all'])], features, _CUT_CELL, {},
                  StudySpec(type=STATIONARY_STUDY))


def _held_disc_spec(sphere):
    features = [FeatureSpec('rim', 'fixed', ['disc']),
                FeatureSpec('weight', 'body_force', ['disc'], {'f_x': 0.0, 'f_y': _BODY_FORCE}),
                FeatureSpec('centre', 'solid_probe', ['centre'], {'component': 'u_y'})]
    if not sphere:
        features.append(FeatureSpec('mirror', 'symmetry', ['x_lo']))
    return _model('half disc held on its outline', (1.5 * _DISC, 3.0 * _DISC),
                  [GeometrySpec('disc', 'circle', {'cx': 0.0, 'cy': 1.5 * _DISC, 'r': _DISC}),
                   GeometrySpec('centre', 'point', {'x': 0.0, 'y': 1.5 * _DISC})],
                  [MaterialSpec('body', properties=_elastic(*_ELASTIC), selection=['disc'])], features, 0.5 * _DISC,
                  {'geometry': 'axisymmetric'} if sphere else {}, StudySpec(type=STATIONARY_STUDY))


def _check_cut_outlines(checks, results_by_name):
    from ...model.builder import ModelError, build
    half, full = results_by_name['half_block'], results_by_name['full_block']
    force = _SHEAR * math.pi * _DISC
    checks.add_relative('half block: force on the outline', _reaction(half, 'floor')[1], -force, _LAME_TOLERANCE)
    checks.add_relative('full block: force on the outline', _reaction(full, 'floor')[1], -2.0 * force, _LAME_TOLERANCE)
    for name in ('middle', 'above'):
        checks.add_relative(f'half block: u_y {name} as in the full block', last_value(half, _SOLID, name),
                            last_value(full, _SOLID, name), _CUT_TOLERANCE)
    youngs, nu = _ELASTIC
    lame_lambda, mu = youngs * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), youngs / (2.0 * (1.0 + nu))
    for run, factor in (('held_disc', 6.0), ('held_sphere', 8.0)):
        checks.add_relative(f'{run}: u at the centre, on the cut', last_value(results_by_name[run], _SOLID, 'centre'),
                            _BODY_FORCE * _DISC ** 2 / (2.0 * lame_lambda + factor * mu), _CENTRE_TOLERANCE)
    side = 2.0 * _DISC
    message = ''
    try:
        build(_model('outline on mirror planes only', (side, side),
                     [GeometrySpec('body', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': side, 'y1': side})],
                     [MaterialSpec('body', properties=_elastic(*_ELASTIC), selection=['body'])],
                     [FeatureSpec('drag', 'boundary_load', ['body'], {'t_y': _SHEAR}),
                      FeatureSpec('mirror', 'symmetry', ['x_lo', 'x_hi', 'y_lo', 'y_hi'])], side, {},
                     StudySpec(type=STATIONARY_STUDY)), log=lambda level, text: None).close()
    except ModelError as error:
        message = str(error)
    checks.add('an outline on mirror planes only is refused', 'has no edge to act on' in message, message)


def _specs():
    return {'cylinder': _lame_spec(False), 'sphere': _lame_spec(True), 'strip': _strip_spec(TRIANGLE_MESH),
            'strip_cells': _strip_spec(TENSOR_MESH), 'half_block': _disc_block_spec(False),
            'full_block': _disc_block_spec(True), 'held_disc': _held_disc_spec(False),
            'held_sphere': _held_disc_spec(True)}


def _wall_displacement(sphere):
    """Lame's radial displacement at r = a: u = C r + D / r^k (k = 1 cylinder in plane strain, 2 sphere) with sigma_rr =
    -p_in at a and -p_out at b."""
    inner, outer = _RADII
    youngs, nu = _ELASTIC
    power = 2 if sphere else 1
    uniform = youngs / (1.0 - 2.0 * nu) / (1.0 if sphere else 1.0 + nu)      # sigma_rr of u = r
    decaying = -(2.0 if sphere else 1.0) * youngs / (1.0 + nu)               # sigma_rr r^(k + 1) of u = r^-k
    rows = [[uniform, decaying / radius ** (power + 1)] for radius in _RADII]
    first, second = np.linalg.solve(np.array(rows), np.array([-_INSIDE, -_OUTSIDE]))
    return first * inner + second / inner ** power


def _check(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()
    inner, outer = _RADII
    for run in ('cylinder', 'sphere'):
        results, expected = results_by_name[run], _wall_displacement(run == 'sphere')
        for name, share in (('u_x', math.cos(_ANGLE)), ('u_y', math.sin(_ANGLE))):
            value = last_value(results, _SOLID, f'probe_{name}')
            checks.add_error(f'{run}: {name} at the hole', abs(value - share * expected) / abs(expected),
                             _LAME_TOLERANCE, value=value, expected=share * expected)
    # force balance: the pressures push the quarter ring by p_in a - p_out b along x and y; on the outline of 'body' the
    # straight sides are loaded too (they lie on the held faces: p_out (b - a) more)
    force = -(_INSIDE * inner - _OUTSIDE * outer) - _OUTSIDE * (outer - inner)
    for face, component in (('x_lo', 0), ('y_lo', 1)):
        checks.add_relative(f'cylinder: reaction on {face}',
                            _reaction(results_by_name['cylinder'], f'hold_{face}')[component], force, _FORCE_TOLERANCE)
    half_disc = math.pi * (_INSIDE * inner ** 2 - _OUTSIDE * outer ** 2 + _OUTSIDE * (outer ** 2 - inner ** 2))
    checks.add_relative('sphere: reaction on y_lo', _reaction(results_by_name['sphere'], 'hold_y_lo')[1], -half_disc,
                        _FORCE_TOLERANCE)
    length, height = _STRIP
    for run in ('strip', 'strip_cells'):
        results = results_by_name[run]
        start = _END if run == 'strip' else 0.0   # the image runs on from the nodal values into the void ends
        for name, expected in (('stress_xx', -_INSIDE), ('stress_yy', -_OUTSIDE), ('stress_xy', 0.0)):
            field = results.field(f'{_SOLID}.{name}')
            edges = np.linspace(field.extent[0], field.extent[1], field.values.shape[0] + 1)   # uniform cells
            inside = (edges[:-1] >= start - 1e-9) & (edges[1:] <= start + length + 1e-9)
            checks.add_error(f'{run}: {name}', np.abs(field.values[inside] - expected).max() / _INSIDE, _EXACT * 10.0)
        pushed = height - (_INSERT[1] - _INSERT[0] if run == 'strip' else 0.0)
        checks.add_relative(f'{run}: reaction', _reaction(results, 'left_hold')[0], _INSIDE * pushed, _EXACT)
    refused = _strip_spec(TRIANGLE_MESH)
    refused.meshes = [MeshSpec(name='mesh', kind=TENSOR_MESH, mode='uniform', dx=1.5 * _MM)]
    messages = [issue.message for issue in validate(refused) if issue.level == 'error']
    checks.add('a rectangular-cell mesh refuses outlines',
               sum('needs a triangle mesh' in text for text in messages) == 3,
               messages)
    _check_cut_outlines(checks, results_by_name)
    return checks.result()


EDGE_PRESSURE_CASES = (
    SelfTestCase(
        name='solid_edge_pressure',
        label='Solid mechanics 2D: pressure along the normal, loads and supports on object outlines',
        description=(f'Quarter sections with radii {_RADII[0] / _MM:g} and {_RADII[1] / _MM:g} mm (quadratic curved '
                     f'triangles of {_LAME_CELL / _MM:g} mm) under a pressure of {_INSIDE:g} Pa on the outline of the '
                     f'hole and {_OUTSIDE:g} Pa on that of the body: the thick cylinder in plane strain (the inner '
                     'pressure swept on one build) and the thick sphere, axisymmetric (the inner pressure an '
                     f"expression of t in slow dynamics), against Lame's wall displacement ({_LAME_TOLERANCE:g}) and "
                     f'the exact resultants on the symmetry planes ({_FORCE_TOLERANCE:g}). A strip of linear triangles '
                     'held and pressed on the outlines of void end pieces, and the same strip on rectangular cells '
                     f'pressed on outer faces: uniform stresses ({10.0 * _EXACT:g}) and reaction ({_EXACT:g}); the '
                     'pressure on a solid insert acts only where it borders the void. '
                     'Objects on rectangular cells are refused. The outline of a disc cut by a mirror plane or the '
                     'axis acts on its surface only: half of a clamped block with a dragged disc against the full one '
                     f'(force {_LAME_TOLERANCE:g}, displacement {_CUT_TOLERANCE:g}); the centre of a disc and a sphere '
                     f'held on the outline under a body force, closed form ({_CENTRE_TOLERANCE:g}). '
                     'error = number of failed sub-checks, tolerance 0.'),
        specs=_specs, check=_check, max_wall_time=60.0),
)
