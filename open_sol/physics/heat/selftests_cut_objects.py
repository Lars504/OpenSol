"""Self-test of heat conditions on objects that a mirror plane or the axis cuts (fem.object_surfaces) on triangles and
tetrahedra, of the moisture record on such an object, and of the refusal of objects without any surface."""
import math

from ...core.constants import STEFAN_BOLTZMANN, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, last_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_HEAT, _T0 = 'heat', 300.0
_MM = 1e-3

# 'cooled': a body almost isothermal (h a / k ~ 1e-5) that covers the drawn a x H (x c) with mirror planes x = 0 (and
# z = 0; axisymmetric: radius a, y = 0). The heat Q V made in it and the inward flux q S leave through its surface S:
# Q V + q S = S (h (T - T0) + eps sigma (T^4 - T0^4)). Q is set for T = _WARM; a condition on a cut too moves T.
_BOX = (4.0 * _MM, 6.0 * _MM, 2.0 * _MM)
_CELL = 2.0 * _MM
_WARM, _TRANSFER, _EMISSIVITY, _FLUX = 400.0, 50.0, 0.8, 1e3   # K, W/(m^2 K), 1, W/m^2
_LEAVING = (_TRANSFER * (_WARM - _T0) + _EMISSIVITY * STEFAN_BOLTZMANN * (_WARM ** 4 - _T0 ** 4) - _FLUX)   # W/m^2
_COOLED = {'triangles': 2.0 / _BOX[1] + 1.0 / _BOX[0], 'axisymmetric': 2.0 / _BOX[0] + 1.0 / _BOX[1],   # S / V
           'tetrahedra': 1.0 / _BOX[0] + 2.0 / _BOX[1] + 1.0 / _BOX[2]}
_COOLED_TOLERANCE = 1e-4              # of T - T0

# 'held': a body heated by Q and held at T0 on its surface; held on the cut too, its centre stays at T0. Half disc,
# sphere: centre rise Q R^2 / (4 k), / (6 k). Cube: half against full (Kuhn tetrahedra are no mirror image of
# themselves, so the two differ by the discretisation). All: the heat Q V leaves through the surface.
_K, _Q, _RADIUS = 2.0, 1e8, 1.0 * _MM
_CUBE, _CUBE_CELL = 4.0 * _MM, 1.0 * _MM
_CLOSED_TOLERANCE, _CUBE_TOLERANCE, _BALANCE_TOLERANCE = 1e-3, 3e-2, 1e-6


def _model(title, size, geometry, k, features, cell, kind, selection='body', settings=None, derived=()):
    """Heat on one material; the last geometry entries may be points."""
    return ModelSpec(
        title=f'Self-test: {title}',
        domain=DomainSpec(**{f'size_{axis}': length for axis, length in zip('xyz', size)}),
        geometry=geometry, materials=[MaterialSpec('solid', properties={'k': k}, selection=[selection])],
        physics=[PhysicsSpec(_HEAT, 'heat', settings={'T0': _T0, **(settings or {})}, features=features)],
        meshes=[MeshSpec(name='mesh', mode='uniform', dx=cell, **({'kind': kind} if kind else {}),
                         **({'mesher': 'builtin'} if kind == TETRAHEDRON_MESH else {}))],
        derived_values=list(derived), solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _box(size, name='body'):
    return GeometrySpec(name, 'box' if len(size) == 3 else 'rectangle', {
        key: value for axis, length in zip('xyz', size) for key, value in ((f'{axis}0', 0.0), (f'{axis}1', length))})


def _point(position):
    return GeometrySpec('centre', 'point', dict(zip('xyz', position)))


_PROBE = FeatureSpec('middle', 'temperature_probe', ['centre'])
_CONDITIONS = (('temperature', {'temperature': _T0}), ('convection', {'h': _TRANSFER, 'T_ext': _T0}),
               ('radiation', {'emissivity': _EMISSIVITY, 'T_amb': _T0}), ('heat_flux', {'flux': _FLUX}))


def _cooled_spec(run):
    volumetric, ring = run == 'tetrahedra', run == 'axisymmetric'
    size = _BOX if volumetric else _BOX[:2]
    planes = ['x_lo', 'z_lo'] if volumetric else ['y_lo'] if ring else ['x_lo']
    features = [*(FeatureSpec(name, name, ['body'], dict(values)) for name, values in _CONDITIONS[1:]),
                FeatureSpec('source', 'heat_source', ['body'], {'Q': _LEAVING * _COOLED[run]}),
                FeatureSpec('mirror', 'symmetry', planes), _PROBE]
    return _model(f'cooled body cut by mirror planes ({run})', size,
                  [_box(size), _point([0.5 * length for length in size])], 1e5, features, _CELL,
                  TETRAHEDRON_MESH if volumetric else TRIANGLE_MESH, selection='all',
                  settings={'discretization': 'linear', **({'geometry': 'axisymmetric'} if ring else {})})


_FLOW = (DerivedValueSpec('flow', f'{_HEAT}_surface_heat_flow', [], 'expression'),)


def _held_features(mirror):
    return [FeatureSpec('rim', 'temperature', ['body'], {'temperature': _T0}),
            FeatureSpec('surface', 'thermoelectric_junction', ['body']),
            FeatureSpec('source', 'heat_source', ['body'], {'Q': _Q}), _PROBE,
            *([FeatureSpec('mirror', 'symmetry', ['x_lo'])] if mirror else [])]


def _round_spec(sphere):
    middle = 1.5 * _RADIUS
    return _model(f"heated {'sphere' if sphere else 'half disc'} held on its outline", (middle, 2.0 * middle),
                  [GeometrySpec('body', 'circle', {'cx': 0.0, 'cy': middle, 'r': _RADIUS}), _point((0.0, middle))], _K,
                  _held_features(not sphere), 0.25 * _RADIUS, TRIANGLE_MESH, derived=_FLOW,
                  settings={'discretization': 'quadratic', **({'geometry': 'axisymmetric'} if sphere else {})})


def _cube_spec(full):
    half = 0.5 * _CUBE
    size = (_CUBE if full else half, _CUBE, _CUBE)
    return _model(f"heated {'cube' if full else 'half cube'} held on its surface", size,
                  [_box(size), _point((half if full else 0.0, half, half))], _K, _held_features(not full), _CUBE_CELL,
                  TETRAHEDRON_MESH, settings={'discretization': 'quadratic'}, derived=_FLOW)


def _moisture_spec():
    """The two layers of moisture_layered_permeation between a wet and a dry face, along y; the mirror plane x = 0 is
    the one of a heat physics beside it."""
    from ..moisture.selftests import _DRY, _LAYER_CELL, _LAYER_T, _WET, _layer_materials, _stack
    size, layers = _stack('y', 'xy')
    materials = _layer_materials()
    for material in materials:
        material.properties['k'] = 1.0
    size = (size['x'], size['y'])
    spec = _model('water at a body cut by the mirror plane of another physics', size, [_box(size), *layers], 1.0,
                  [FeatureSpec('mirror', 'symmetry', ['x_lo']),
                   FeatureSpec('hold', 'temperature', ['y_lo'], {'temperature': _T0})], _LAYER_CELL, TRIANGLE_MESH)
    spec.materials = materials
    spec.physics.append(PhysicsSpec('moisture', 'moisture_transport', settings={'temperature': _LAYER_T}, features=[
        FeatureSpec('wet', 'ambient_humidity', ['y_lo'], {'relative_humidity': _WET}),
        FeatureSpec('dry', 'ambient_humidity', ['y_hi'], {'relative_humidity': _DRY}),
        FeatureSpec('skin', 'interface_moisture', ['body'], {'quantity': 'vapour_pressure'})]))
    return spec


def _specs():
    return {**{run: _cooled_spec(run) for run in _COOLED}, 'disc': _round_spec(False), 'sphere': _round_spec(True),
            'half_cube': _cube_spec(False), 'full_cube': _cube_spec(True), 'moisture': _moisture_spec()}


def _check_held(checks, results_by_name):
    rises = {run: last_value(results_by_name[run], _HEAT, 'middle') - _T0
             for run in ('disc', 'sphere', 'half_cube', 'full_cube')}
    volumes = {'disc': (0.5 * math.pi * _RADIUS ** 2, 2.0), 'sphere': (4.0 / 3.0 * math.pi * _RADIUS ** 3, 1.0),
               'half_cube': (0.5 * _CUBE ** 3, 2.0), 'full_cube': (_CUBE ** 3, 1.0)}   # drawn, x mirror copies
    for run, factor in (('disc', 4.0), ('sphere', 6.0)):
        checks.add_relative(f'{run}: rise at the centre', rises[run], _Q * _RADIUS ** 2 / (factor * _K),
                            _CLOSED_TOLERANCE)
    checks.add_relative('cube: rise at the centre, half against full', rises['half_cube'], rises['full_cube'],
                        _CUBE_TOLERANCE)
    for run, (volume, copies) in volumes.items():
        checks.add_relative(f'{run}: heat through the surface of the whole body',
                            float(results_by_name[run].summary()['derived']['flow']), -_Q * volume * copies,
                            _BALANCE_TOLERANCE if run.endswith('cube') else _CLOSED_TOLERANCE)


def _check_moisture(checks, results):
    """Mean vapour pressure over the lower, upper and right side: linear per layer (series resistances d / (D S))."""
    from ..moisture.laws import saturation_pressure
    from ..moisture.selftests import _DRY, _LAYER_T, _LAYER_WIDTH, _LAYERS, _WET, _law
    wet, dry = (humidity * saturation_pressure(_LAYER_T) for humidity in (_WET, _DRY))
    (lower, *first), (upper, *second) = _LAYERS.values()
    resistances = [thickness / (_law(law[0], -law[1], _LAYER_T) * _law(law[2], law[3], _LAYER_T))
                   for thickness, law in ((lower, first), (upper, second))]
    between = wet - (wet - dry) * resistances[0] / sum(resistances)
    side = 0.5 * (lower * (wet + between) + upper * (between + dry))
    checks.add_relative('moisture: mean vapour pressure on the surface of the body',
                        float(results.result('moisture', 'skin')['values'][-1]),
                        (_LAYER_WIDTH * (wet + dry) + side) / (2.0 * _LAYER_WIDTH + lower + upper), _BALANCE_TOLERANCE)


def _check_refusals(checks):
    from ...model.builder import ModelError, build
    size = _BOX[:2]
    for kind, body, text in ((TRIANGLE_MESH, size, 'has no edge to act on'),
                             (TETRAHEDRON_MESH, _BOX, 'has no face to act on'),
                             ('', size, 'has no perimeter to act on')):
        for name, values in _CONDITIONS[:1] if kind == TETRAHEDRON_MESH else _CONDITIONS:
            planes = [f'{axis}_{side}' for axis in 'xyz'[:len(body)] for side in ('lo', 'hi')]
            features = [FeatureSpec(name, name, ['body'], dict(values)), FeatureSpec('mirror', 'symmetry', planes)]
            if name == 'heat_flux':   # a steady solve needs an anchor
                features.append(FeatureSpec('sides', 'out_of_plane_convection', ['all'], {'h': 1.0, 'thickness': _MM}))
            spec = _model('body without a surface', body, [_box(body)], 1.0, features, _CELL, kind, selection='all')
            message = ''
            try:
                build(spec, log=lambda level, text: None).close()
            except ModelError as error:
                message = str(error)
            checks.add(f"{kind or 'rectangular'}: {name} on an object without a surface is refused", text in message,
                       message)


def _check(results_by_name):
    checks = SubChecks()
    for run in _COOLED:
        checks.add_relative(f'{run}: rise of the cooled body', last_value(results_by_name[run], _HEAT, 'middle') - _T0,
                            _WARM - _T0, _COOLED_TOLERANCE)
    _check_held(checks, results_by_name)
    _check_moisture(checks, results_by_name['moisture'])
    _check_refusals(checks)
    return checks.result()


CUT_OBJECT_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_cut_objects',
        label='Heat: conditions on objects cut by a mirror plane or the axis',
        description=('CPU, triangles (planar and axisymmetric) and tetrahedra. An almost isothermal heated body cut by '
                     'mirror planes, with convection, radiation and a heat flux on the object: temperature against the '
                     f'heat balance of its surface without the cuts ({_COOLED_TOLERANCE:g} of the rise). A heated half '
                     'disc and a sphere held at a temperature on the outline: rise at the centre and heat flow against '
                     f'the closed form ({_CLOSED_TOLERANCE:g}); a heated half cube against the full one '
                     f'({_CUBE_TOLERANCE:g}), their heat flow against the heat made ({_BALANCE_TOLERANCE:g}). Mean '
                     'vapour pressure on a layered body cut by the mirror plane of another physics '
                     f'({_BALANCE_TOLERANCE:g}). An object without any surface is refused, on rectangular cells too. '
                     'error = number of failed sub-checks, tolerance 0.'),
        specs=_specs, check=_check, max_wall_time=60.0),
)
