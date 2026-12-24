"""Self-test of loads, supports and springs on objects that a mirror plane or the axis cuts, in all four solids on
element meshes (fem.object_surfaces), of the symmetry feature of the nonlinear solids and of the warning at roller faces
(definition_object_surfaces.py)."""
import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, last_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests import _elastic
from .selftests_edge_pressure import _BODY_FORCE, _DISC, _ELASTIC, _SOLID, _held_disc_spec

_MM = 1e-3
_LINEAR, _NONLINEAR = ('solid_mechanics', 'solid_mechanics_3d'), ('nonlinear_solid', 'nonlinear_solid_3d')

# 'sprung': the object covers the drawn part a x H (x c) of a body with mirror planes x = 0 (and z = 0), springs k along
# y, a traction t along y and a pressure p on its surface S (every side but the mirror planes), a body force b along y.
# Next to the springs the body is rigid (k H / E = 1e-5): u_y = (t S + b V) / (k S), and the far side is
# pushed onto the mirror plane with p H (x c). With the cuts loaded or sprung too, S is larger and the pressure
# on x = 0 takes all of it back.
_BOX = (4.0 * _MM, 6.0 * _MM, 2.0 * _MM)
_CELL = 2.0 * _MM
_SPRING, _TRACTION, _FORCE, _PRESSURE = 3e8, 1e3, 1e6, 5e3   # Pa/m, Pa, N/m^3, Pa
_RIGID_TOLERANCE = 1e-4
# 'held': a box fixed on its surface under a body force, half against full; held on the cut too, its centre stays at 0.
# Kuhn tetrahedra are no mirror image of themselves, so the two differ by the discretisation; the nonlinear half has
# the same mesh as the linear one.
_CUBE = 4.0 * _MM
_CUBE_CELL = 1.0 * _MM
_HELD_TOLERANCE, _SAME_TOLERANCE = 3e-2, 1e-6
_FIELD_TOLERANCE = 1e-3     # unfolded u_y of the held disc and sphere (quadratic), inside 0.8 R
# their stress image holds element means: of a linear stress on elements of size h = R / 2 they lose about the variance
# h^2 / 18 of x inside an element, next to its mean square 0.16 R^2: 9 %
_MEANS_TOLERANCE = 0.15


def _box_model(type_name, title, size, features, cell, settings=None, body=None, point=None):
    """A solid filling the window of `size`; the object 'body' covers it unless given."""
    volumetric = type_name.endswith('_3d')
    axes = 'xyz'[:len(size)]
    if body is None:
        body = GeometrySpec('body', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': size[0], 'y1': size[1],
                                                  **({'z0': 0.0, 'z1': size[2]} if volumetric else {})})
    geometry = [body]
    if point is not None:
        geometry.append(GeometrySpec('p', 'point', dict(zip(axes, point))))
        features = [*features, FeatureSpec('u', 'solid_probe', ['p'], {'component': 'u_y'})]
    mesh = MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if volumetric else TRIANGLE_MESH, mode='uniform', dx=cell,
                    **({'mesher': 'builtin'} if volumetric else {}))
    return ModelSpec(
        title=f'Self-test: {title} ({type_name})', domain=DomainSpec(**{f'size_{axis}': length for axis, length
                                                                        in zip(axes, size)}),
        geometry=geometry, materials=[MaterialSpec('solid', properties=_elastic(*_ELASTIC), selection=['all'])],
        physics=[PhysicsSpec(_SOLID, type_name, settings=settings or {}, features=features)], meshes=[mesh],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _along_y(prefix, value, axes):
    return {f'{prefix}_{axis}': value if axis == 'y' else 0.0 for axis in axes}


def _sprung_spec(type_name, hold='symmetry', body=None, selection='body'):
    """The loads stand before the mirror planes in the feature list: the outline is cut whatever the order."""
    axes = 'xyz' if type_name.endswith('_3d') else 'xy'
    traction, pressure = _along_y('t', _TRACTION, axes), {'pressure': _PRESSURE}
    if type_name in _LINEAR:
        loads = [FeatureSpec('push', 'boundary_load', [selection], {**traction, **pressure})]
    else:
        loads = [FeatureSpec('push', 'boundary_load', [selection], traction),
                 FeatureSpec('gas', 'pressure_load', [selection], {**pressure, 'surface': 'undeformed'})]
    features = [*loads, FeatureSpec('springs', 'spring_support', [selection],
                                    {'directions': 'axes', **_along_y('k', _SPRING, axes)}),
                FeatureSpec('weight', 'body_force', ['all'], _along_y('f', _FORCE, axes)),
                FeatureSpec('mirror', hold, ['x_lo'])]
    if len(axes) == 3:
        features.append(FeatureSpec('mirror_z', hold, ['z_lo']))
    size = _BOX[:len(axes)]
    return _box_model(type_name, 'sprung body cut by mirror planes', size, features, _CELL,
                      {'discretization': 'linear'}, body, tuple(0.5 * length for length in size))


def _held_box_spec(type_name, full=False):
    features = [FeatureSpec('rim', 'fixed', ['body']),
                FeatureSpec('weight', 'body_force', ['all'], _along_y('f', _BODY_FORCE, 'xyz'))]
    if not full:
        features.append(FeatureSpec('mirror', 'symmetry', ['x_lo']))
    half = 0.5 * _CUBE
    return _box_model(type_name, 'box held on its surface', (_CUBE if full else half, _CUBE, _CUBE), features,
                      _CUBE_CELL, {'discretization': 'quadratic'}, point=(half if full else 0.0, half, half))


def _nonlinear_disc_spec(sphere):
    spec = _held_disc_spec(sphere)
    spec.physics[0].type = _NONLINEAR[0]
    return spec


def _specs():
    specs = {f'sprung_{type_name}': _sprung_spec(type_name) for type_name in _LINEAR + _NONLINEAR}
    specs.update(half_box=_held_box_spec(_LINEAR[1]), full_box=_held_box_spec(_LINEAR[1], full=True),
                 half_box_nonlinear=_held_box_spec(_NONLINEAR[1]), disc=_nonlinear_disc_spec(False),
                 sphere=_nonlinear_disc_spec(True))
    return specs


def _check_sprung(checks, results_by_name):
    a, height, depth = _BOX
    for type_name in _LINEAR + _NONLINEAR:
        volumetric = type_name.endswith('_3d')
        side = height * (depth if volumetric else 1.0)                              # x_hi, seen from the mirror plane
        surface = side + 2.0 * a * (depth if volumetric else 1.0) + (a * height if volumetric else 0.0)
        volume = a * side
        results = results_by_name[f'sprung_{type_name}']
        checks.add_relative(f'{type_name}: u_y on the springs', last_value(results, _SOLID, 'u'),
                            (_TRACTION * surface + _FORCE * volume) / (_SPRING * surface), _RIGID_TOLERANCE)
        checks.add_relative(f'{type_name}: force across the mirror plane',
                            float(results.result(_SOLID, 'mirror')['F_x']), _PRESSURE * side, _RIGID_TOLERANCE)


def _check_held(checks, results_by_name):
    half, full, nonlinear = (last_value(results_by_name[run], _SOLID, 'u')
                             for run in ('half_box', 'full_box', 'half_box_nonlinear'))
    checks.add_relative('box held on its surface: u_y at the centre, half against full', half, full, _HELD_TOLERANCE)
    checks.add_relative('box held on its surface: nonlinear against linear', nonlinear, half, _SAME_TOLERANCE)
    youngs, nu = _ELASTIC
    lame_lambda, mu = youngs * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), youngs / (2.0 * (1.0 + nu))
    for run, factor in (('disc', 6.0), ('sphere', 8.0)):   # u_y = c (R^2 - r^2), stress_xy = -2 c mu x
        c = _BODY_FORCE / (2.0 * lame_lambda + factor * mu)
        images = {}
        for name in ('u_y', 'stress_xy'):
            field = results_by_name[run].field(f'{_SOLID}.{name}', unfold=True)
            x0, x1, y0, y1 = field.extent
            images[name] = np.asarray(field.values, dtype=np.float64)
        nx, ny = images['u_y'].shape
        x, y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx,
                           y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny - 1.5 * _DISC, indexing='ij')
        inside = np.hypot(x, y) < 0.8 * _DISC
        checks.add(f'{run}: the unfolded image covers both sides', abs(x0 + x1) < 1e-9 * x1, field.extent)
        displacement = c * (_DISC ** 2 - x ** 2 - y ** 2)
        checks.add_error(f'{run}: unfolded u_y', np.abs(images['u_y'] - displacement)[inside].max()
                         / (c * _DISC ** 2), _FIELD_TOLERANCE)
        shear, exact = images['stress_xy'], (-2.0 * c * mu * x)[inside]
        checks.add_error(f'{run}: unfolded stress_xy is odd', np.abs(shear + shear[::-1])[inside].max()
                         / np.abs(shear).max(), _SAME_TOLERANCE)
        checks.add_error(f'{run}: unfolded stress_xy along the closed form',
                         abs(float(shear[inside] @ exact) / float(exact @ exact) - 1.0), _MEANS_TOLERANCE)


def _check_refusals(checks):
    from ...model.builder import ModelError, build
    from ...model.validate import validate

    def warnings(spec):
        return [issue.message for issue in validate(spec) if 'held by the roller' in issue.message]

    for type_name in _LINEAR + _NONLINEAR:
        volumetric = type_name.endswith('_3d')
        found = warnings(_sprung_spec(type_name, hold='roller'))
        checks.add(f'{type_name}: a roller under each load and spring is named',
                   len(found) == (2 if type_name in _LINEAR else 3)
                   and all('body reaches x_lo' in text and "'mirror'" in text for text in found), found)
        checks.add(f'{type_name}: a symmetry face is quiet', not warnings(_sprung_spec(type_name)))
        both = _sprung_spec(type_name, selection='x_lo')
        found = [issue.path for issue in validate(both) if issue.level == 'error']
        checks.add(f'{type_name}: loads and springs on the symmetry face itself are refused',
                   len(found) >= (2 if type_name in _LINEAR else 3), found)
        radius = 0.25 * _BOX[2]
        centre = {'cx': radius, 'cy': 0.5 * _BOX[1], 'r': radius, **({'cz': radius} if volumetric else {})}
        touching = GeometrySpec('body', 'sphere' if volumetric else 'circle', centre)
        found = warnings(_sprung_spec(type_name, hold='roller', body=touching))
        checks.add(f'{type_name}: an object that only touches the roller is quiet', not found, found)
        cavity = _sprung_spec(type_name, hold='roller')
        cavity.geometry[0].params['x1'] = 0.5 * _BOX[0]
        cavity.materials.append(MaterialSpec('void', properties={'youngs_modulus': 0.0}, selection=['body']))
        found = warnings(cavity)
        checks.add(f'{type_name}: a cavity cut by the roller is quiet', not found, found)
        if type_name == _LINEAR[0]:   # solid_edge_pressure has it
            continue
        nothing = _sprung_spec(type_name)
        nothing.physics[0].features = [feature for feature in nothing.physics[0].features
                                       if feature.type in ('boundary_load', 'solid_probe')]
        nothing.physics[0].features.append(FeatureSpec('mirror', 'symmetry', [
            f'{axis}_{side}' for axis in ('xyz' if volumetric else 'xy') for side in ('lo', 'hi')]))
        message = ''
        try:
            build(nothing, log=lambda level, text: None).close()
        except ModelError as error:
            message = str(error)
        checks.add(f'{type_name}: an object on mirror planes only is refused',
                   f"has no {'face' if volumetric else 'edge'} to act on" in message, message)


def _check(results_by_name):
    checks = SubChecks()
    _check_sprung(checks, results_by_name)
    _check_held(checks, results_by_name)
    _check_refusals(checks)
    return checks.result()


CUT_OBJECT_CASES = (
    SelfTestCase(
        name='solid_cut_objects',
        label='Solids: loads, supports and springs on objects cut by a mirror plane or the axis',
        description=('CPU, linear and nonlinear solid in 2D and 3D. A body almost rigid beside its springs, cut by '
                     'mirror planes (symmetry feature), with springs, traction and pressure on the object and a body '
                     'force: displacement and force across the mirror plane against the balance of forces on the '
                     f'surface without the cuts ({_RIGID_TOLERANCE:g}). A box fixed on its surface under a body force, '
                     f'half against full tetrahedra ({_HELD_TOLERANCE:g}) and nonlinear against linear '
                     f'({_SAME_TOLERANCE:g}). A disc and a sphere (axisymmetric) of the nonlinear solid held on the '
                     'outline: displacement unfolded over the mirror plane and the axis against the closed form '
                     f'({_FIELD_TOLERANCE:g}), the shear stress odd ({_SAME_TOLERANCE:g}) and along its closed form '
                     f'({_MEANS_TOLERANCE:g}, element means). The roller warning appears only where a solid object '
                     'reaches the roller, and an object whose whole outline lies on mirror planes is refused. '
                     'error = number of failed sub-checks, tolerance 0.'),
        specs=_specs, check=_check, max_wall_time=60.0),
)
