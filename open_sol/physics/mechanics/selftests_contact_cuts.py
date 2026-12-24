"""Self-test of contacts and gas films on objects that a mirror plane cuts (object_surfaces.py, definition_contact.py,
definition_gas_film.py): the pressure at the node on the plane, half against full, a rigid plane on the mirror plane,
thin contact pairs, the drag of a slide film, and the warnings at roller faces."""
import math

import numpy as np

from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec, PhysicsSpec, StudySpec
from .selftests import _elastic
from .selftests_cut_objects import _LINEAR, _NONLINEAR, _box_model
from .selftests_edge_pressure import _ELASTIC, _SOLID

_MM = 1e-3

# A block (half width a, height H) pushed by its top onto a rigid disc / sphere centred under the mirror plane(s), the
# contact 2 to 3 cells wide; contact on the object. The same model with contact on the outer face at the obstacle has no
# cut and nothing else in contact, so its result is the same to round-off. The full model has another mesh.
_BLOCK, _BLOCK_CELL = (1.0 * _MM, 1.0 * _MM), 0.125 * _MM
_CUBE, _CUBE_CELL = (1.0 * _MM, 1.0 * _MM, 0.75 * _MM), 0.25 * _MM
_ROUND = {'nonlinear_solid': (4.0 * _MM, 0.05 * _MM), 'nonlinear_solid_3d': (4.0 * _MM, 0.1 * _MM)}   # radius, push
_SAME_TOLERANCE = 1e-9
_FULL_TOLERANCES = {'nonlinear_solid': 1e-2, 'nonlinear_solid_3d': 3e-2}   # the full mesh is no mirror image of itself
# 'stop': a block pushed sideways onto a rigid plane on the mirror plane of another physics: F = E' H d / a
_STOP_PUSH = 1e-3 * _MM
_STOP_TOLERANCE = 1e-5
# 'columns': two columns two cells wide on each other: the pressure is the same at every node
_COLUMN = {'width': 1.0 * _MM, 'height': 2.0 * _MM, 'clearance': 0.25 * _MM, 'cell': 0.5 * _MM, 'press': 2e-3 * _MM}
_UNIFORM_TOLERANCE = 1e-5
# films: a block w x H (x depth) of nu = 0 on its fixed foot, its top moved by d along y far below resonance: u_y = d y
# / H on its sides, so P = Z omega^2 d^2 / 2 x (perimeter off the planes) x H / 3
_FILM_BLOCK, _FILM_CELL = (1e-6, 0.5e-6, 0.75e-6), 0.25e-6
_FILM = {'gap': 2e-6, 'viscosity': 1.81e-5, 'slide_model': 'couette', 'mean_free_path': 0.0}
_FILM_STROKE, _FILM_HZ = 1e-12, 1e5
_FILM_TOLERANCE = 1e-6


def _solved(spec):
    """(solver after one static solve, close function)."""
    from ...model.builder import build
    session = build(spec, log=lambda level, text: None)
    solver = session.sim.physics[_SOLID]
    solver.step(0.0, math.inf)
    return solver, session.close


def _press_spec(type_name, selection, full=False, hold='symmetry'):
    """The block on the round obstacle; selection: the object 'body' or the outer face beside the obstacle."""
    volumetric = type_name.endswith('_3d')
    size, cell = (_CUBE, _CUBE_CELL) if volumetric else (_BLOCK, _BLOCK_CELL)
    axes, up = ('xyz', 'z') if volumetric else ('xy', 'y')
    centre = dict.fromkeys(axes, 0.0)
    if full:
        size = (*(2.0 * length for length in size[:-1]), size[-1])
        centre.update({axis: 0.5 * length for axis, length in zip(axes[:-1], size)})
    radius, push = _ROUND[type_name]
    centre[up] = -radius
    features = [FeatureSpec('obstacle', 'rigid_contact', [selection],
                            {'shape': 'sphere' if volumetric else 'disc', 'radius': radius,
                             **{f'point_{axis}': value for axis, value in centre.items()}}),
                FeatureSpec('push', 'displacement', [f'{up}_hi'],
                            {f'u_{axis}': -push if axis == up else 0.0 for axis in axes})]
    if not full:
        features.append(FeatureSpec('mirror', hold, [f'{axis}_lo' for axis in axes[:-1]]))
    return _box_model(type_name, 'block on a round obstacle', size, features, cell,
                      {'discretization': 'linear' if volumetric else 'quadratic', 'load_steps': 2, 'tolerance': 1e-11})


def _pressed(spec, centre):
    """(pressure at the contact node at `centre`, contact table, error indicator) of a solved block."""
    solver, close = _solved(spec)
    try:
        contact = solver.contacts[0]
        at_node = np.linalg.norm(contact.reference - np.asarray(centre), axis=-1) < 1e-9 * _MM
        values = contact.state['pressure'][at_node]
        table = solver.contact_table(contact)
        return float(values.max()), table, np.asarray(solver.error_indicator())
    finally:
        close()


def _check_press(checks):
    for type_name in _NONLINEAR:
        volumetric = type_name.endswith('_3d')
        zero = (0.0,) * (3 if volumetric else 2)
        middle = (*(_CUBE[:2] if volumetric else _BLOCK[:1]), 0.0)
        pressure, table, eta = _pressed(_press_spec(type_name, 'body'), zero)
        face_pressure, face_table, face_eta = _pressed(_press_spec(type_name, 'z_lo' if volumetric else 'y_lo'), zero)
        full_pressure, full_table, _ = _pressed(_press_spec(type_name, 'body', full=True), middle)
        size = 'contact_area' if volumetric else 'contact_length'
        parts = 4.0 if volumetric else 2.0
        checks.add_relative(f'{type_name}: pressure on the plane, object against face', pressure, face_pressure,
                            _SAME_TOLERANCE)
        for name in ('F_n', 'gap_min', 'pressure_max', size):
            checks.add_relative(f'{type_name}: {name}, object against face', table[name], face_table[name],
                                _SAME_TOLERANCE)
        checks.add_error(f'{type_name}: error indicator, object against face', np.abs(eta - face_eta).max()
                         / face_eta.max(), 1e3 * _SAME_TOLERANCE)
        checks.add_relative(f'{type_name}: pressure on the plane, half against full', pressure, full_pressure,
                            _FULL_TOLERANCES[type_name])
        checks.add_relative(f'{type_name}: force, half against full', parts * table['F_n'], full_table['F_n'],
                            _FULL_TOLERANCES[type_name])


def _stop_spec(type_name, selection='body'):
    """A block that a rigid plane stops on x = 0, the mirror plane of the heat conduction only."""
    volumetric = type_name.endswith('_3d')
    axes, size = ('xyz', _CUBE) if volumetric else ('xy', _BLOCK)
    features = [FeatureSpec('stop', 'rigid_contact', [selection],
                            {**{f'normal_{axis}': float(axis == 'x') for axis in axes},
                             'method': 'augmented_lagrangian'}),
                FeatureSpec('push', 'displacement', ['x_hi'],
                            {f'u_{axis}': -_STOP_PUSH if axis == 'x' else None for axis in axes}),
                FeatureSpec('slide', 'roller', [f'{axis}_lo' for axis in axes[1:]])]
    spec = _box_model(type_name, 'block stopped on a mirror plane', size, features, 0.25 * _MM,
                      {'discretization': 'linear', 'tolerance': 1e-11, 'contact_tolerance': 1e-7})
    spec.materials[0].properties['k'] = 1.0
    spec.physics.append(PhysicsSpec('heat', 'heat', features=[
        FeatureSpec('mirror', 'symmetry', ['x_lo']),
        FeatureSpec('warm', 'temperature', ['x_hi'], {'temperature': 300.0})]))
    return spec


def _check_stop(checks):
    youngs, nu = _ELASTIC
    for type_name in _NONLINEAR:
        volumetric = type_name.endswith('_3d')
        area = _CUBE[1] * _CUBE[2] if volumetric else _BLOCK[1]
        force = youngs / (1.0 if volumetric else 1.0 - nu * nu) * area * _STOP_PUSH / _BLOCK[0]
        for selection in ('body', 'x_lo'):
            solver, close = _solved(_stop_spec(type_name, selection))
            try:
                table = solver.contact_table(solver.contacts[0])
            finally:
                close()
            checks.add_relative(f'{type_name}: rigid plane on the mirror plane, contact on {selection}', table['F_x'],
                                force, _STOP_TOLERANCE)


def _columns_spec(kind, order):
    width, height, clearance = _COLUMN['width'], _COLUMN['height'], _COLUMN['clearance']
    top = 2.0 * height + clearance
    lower, upper = (GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': low, 'x1': width, 'y1': low + height})
                    for name, low in (('lower', 0.0), ('upper', height + clearance)))
    params = {'method': 'augmented_lagrangian'}
    contact = (FeatureSpec('interface', kind, ['upper'], {'master': ['lower'], **params}) if kind == 'contact_pair'
               else FeatureSpec('interface', kind, ['lower', 'upper'], params))
    features = [contact, FeatureSpec('mirror', 'symmetry', ['x_lo']), FeatureSpec('floor', 'roller', ['y_lo']),
                FeatureSpec('push', 'displacement', ['y_hi'], {'u_x': None, 'u_y': -clearance - _COLUMN['press']})]
    spec = _box_model(_NONLINEAR[0], f'columns on each other ({kind})', (2.0 * width, top), features, _COLUMN['cell'],
                      {'discretization': order, 'load_steps': 2, 'contact_tolerance': 1e-7, 'contact_iterations': 60},
                      body=lower)
    spec.geometry.append(upper)
    spec.materials[0].selection = ['lower', 'upper']
    return spec


def _check_columns(checks):
    youngs, nu = _ELASTIC
    expected = youngs / (1.0 - nu * nu) * _COLUMN['press'] / (2.0 * _COLUMN['height'])
    for kind in ('contact_pair', 'self_contact'):
        for order in ('linear', 'quadratic'):
            solver, close = _solved(_columns_spec(kind, order))
            try:
                contact = solver.contacts[0]
                reference = np.zeros((contact.slave_nodes.size, 2))
                reference[contact.slave_node_of.ravel()] = contact.slave_reference.reshape(-1, 2)
                height = _COLUMN['height'] + (_COLUMN['clearance'] if kind == 'contact_pair' else 0.0)
                facing = np.abs(reference[:, 1] - height) < 1e-6 * _MM
                on_plane = facing & (reference[:, 0] < 1e-9 * _MM)
                pressure = contact.state['pressure']
                checks.add_relative(f'{kind} {order}: pressure at the node on the plane', pressure[on_plane].max(),
                                    expected, 1e-2)
                checks.add_error(f'{kind} {order}: uniform pressure', np.ptp(pressure[facing]) / expected,
                                 _UNIFORM_TOLERANCE)
            finally:
                close()


def _film_spec(type_name, full=False, hold='symmetry', **film):
    """The slide film on the object; on triangles also a squeeze film with gap_side auto."""
    volumetric = type_name.endswith('_3d')
    width, height, depth = _FILM_BLOCK
    size = (2.0 * width if full else width, height, *((2.0 * depth if full else depth,) if volumetric else ()))
    axes = 'xyz'[:len(size)]
    features = [FeatureSpec('drag', 'slide_film_damping', ['body'], {**_FILM, **film}),
                FeatureSpec('foot', 'fixed', ['y_lo']),
                FeatureSpec('drive', 'displacement', ['y_hi'],
                            {f'u_{axis}': _FILM_STROKE if axis == 'y' else 0.0 for axis in axes})]
    if not volumetric:
        features.append(FeatureSpec('squeeze', 'squeeze_film_damping', ['body'], {'gap': 2e-6, 'vents': 'none'}))
    if not full:
        features.append(FeatureSpec('mirror', hold, ['x_lo', 'z_lo'] if volumetric else ['x_lo']))
    spec = _box_model(type_name, 'slide film on a cut block', size, features, _FILM_CELL)
    spec.materials = [MaterialSpec('solid', properties=_elastic(100e9, 0.0, rho=2000.0), selection=['all'])]
    spec.study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [_FILM_HZ], 'snapshots': 'none'})
    return spec


def _specs():
    return {f'{type_name}_{part}': _film_spec(type_name, full=part == 'full') for type_name in _LINEAR
            for part in ('half', 'full')}


def _check_films(checks, results_by_name):
    width, height, depth = _FILM_BLOCK
    per_side = 0.5 * _FILM['viscosity'] / _FILM['gap'] * (2.0 * math.pi * _FILM_HZ * _FILM_STROKE) ** 2 * height / 3.0
    for type_name in _LINEAR:
        volumetric = type_name.endswith('_3d')
        for part, factor in (('half', 1.0), ('full', 2.0)):   # factor: drawn width (and depth) / those of the half
            results = results_by_name[f'{type_name}_{part}']
            table = results.result(_SOLID, 'drag')
            sides = factor * factor * (width + depth) if volumetric else factor   # perimeter; 2D: number of sides
            ends = 2.0 * factor * width * (factor * depth if volumetric else 1.0)
            checks.add_relative(f'{type_name} {part}: power of the slide film',
                                table['rows'][0][list(table['columns']).index('power')], per_side * sides,
                                _FILM_TOLERANCE)
            checks.add_relative(f'{type_name} {part}: surface of the slide film',
                                table['area' if volumetric else 'length'], ends + sides * height, _FILM_TOLERANCE)
            if not volumetric:
                checks.add_relative(f'{type_name} {part}: length of the squeeze film',
                                    results.result(_SOLID, 'squeeze')['length'], ends + sides * height,
                                    _FILM_TOLERANCE)


def _check_messages(checks):
    """The roller warning only where the feature acts on the roller face; an object on mirror planes only is refused."""
    from ...model.builder import ModelError, build
    from ...model.validate import validate

    def warnings(spec):
        return [issue.message for issue in validate(spec) if 'held by the roller' in issue.message]

    for type_name in _NONLINEAR:
        sides = 2 if type_name.endswith('_3d') else 1
        found = warnings(_press_spec(type_name, 'body', hold='roller'))
        checks.add(f'{type_name}: a contact zone at a roller face is named', len(found) == 1
                   and 'contact pressure' in found[0] and found[0].count('_lo') == 2 * sides, found)
        aside = _press_spec(type_name, 'body', hold='roller')
        aside.physics[0].features[0].params.update(shape='plane', point_x=_BLOCK[0], normal_x=-1.0,
                                                   **{'normal_z' if sides == 2 else 'normal_y': 0.0})
        aside.physics[0].features[-1].selection = ['x_lo']
        for label, spec in (('a symmetry face', _press_spec(type_name, 'body')),
                            ('contact on an outer face', _press_spec(type_name, 'z_lo' if sides == 2 else 'y_lo',
                                                                     hold='roller')),
                            ('a contact away from the roller', aside)):
            found = warnings(spec)
            checks.add(f'{type_name}: {label} is quiet', not found, found)
    for type_name in _LINEAR:
        found = warnings(_film_spec(type_name, hold='roller'))
        checks.add(f'{type_name}: a slide film on a roller face is named', len(found) == 1, found)
        found = warnings(_film_spec(type_name, hold='roller', face_normals='y'))
        checks.add(f'{type_name}: a slide film on other sides is quiet', not found, found)
    for spec in (_press_spec(_NONLINEAR[0], 'body'), _press_spec(_NONLINEAR[1], 'body'), _film_spec(_LINEAR[0])):
        type_name = spec.physics[0].type
        axes = 'xyz' if type_name.endswith('_3d') else 'xy'
        spec.physics[0].features = [spec.physics[0].features[0], FeatureSpec('mirror', 'symmetry', [
            f'{axis}_{side}' for axis in axes for side in ('lo', 'hi')])]
        message = ''
        try:
            build(spec, log=lambda level, text: None).close()
        except ModelError as error:
            message = str(error)
        checks.add(f'{type_name}: contact or film on mirror planes only is refused',
                   f"has no {'face' if len(axes) == 3 else 'edge'} to act on" in message, message)


def _check(results_by_name):
    checks = SubChecks()
    _check_press(checks)
    _check_stop(checks)
    _check_columns(checks)
    _check_films(checks, results_by_name)
    _check_messages(checks)
    return checks.result()


CONTACT_CUT_CASES = (
    SelfTestCase(
        name='contact_film_cuts',
        label='Contacts and gas films on objects cut by a mirror plane',
        description=('CPU. A block pressed on a rigid disc (2D) and sphere (3D) under its mirror planes (symmetry '
                     'feature), contact on the object: pressure at the node on the plane, force, contact size and '
                     f'error indicator as with contact on the outer face ({_SAME_TOLERANCE:g}), pressure and force '
                     f"against the full model ({_FULL_TOLERANCES['nonlinear_solid']:g}, 3D "
                     f"{_FULL_TOLERANCES['nonlinear_solid_3d']:g}). A rigid plane on the mirror plane of another "
                     f'physics stops the block with the closed-form force ({_STOP_TOLERANCE:g}). Two thin columns on '
                     f'each other (contact_pair, self_contact, P1 and P2): uniform pressure ({_UNIFORM_TOLERANCE:g}). '
                     'Slide film on a cut block, half and full, 2D and 3D: drag power and surface against the closed '
                     f'form without the cuts ({_FILM_TOLERANCE:g}), also the length of a 2D squeeze film. The roller '
                     'warning appears only where the feature acts on the roller face, and an object on mirror planes '
                     'only is refused. error = number of failed sub-checks, tolerance 0.'),
        specs=_specs, check=_check, max_wall_time=60.0),
)
