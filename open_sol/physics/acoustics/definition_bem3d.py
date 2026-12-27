"""Model-layer definition of the 'pressure_acoustics_bem_3d' physics type (3D exterior radiation and scattering by
boundary elements on the surfaces of selected bodies of a tetrahedron mesh: settings, body / incident / probe /
far-field features, validation, estimates) and its selftest loader; registered by
physics/acoustics/definition.register."""
import cmath
import math

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import FREE_MESH_KINDS, TETRAHEDRON_MESH
from ...core.harmonic_probe import harmonic_probe_result
from ...core.memory_estimate import (COMPLEX128_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, RoomSized,
                                     solver_item)
from ...core.solve_method import MethodStep, SolveMethod
from ...model.definition_helpers import (frequency_sweep_counts, linear_solver_mixed, numpy_calls,
                                         validate_points_inside)
from ...model.schema import (FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, PhysicsType, SolverRole,
                             feature_path, solver_backend)
from ...solvers.dense_lu import SINGLE_ROOM_FACTOR
from ...solvers.solve_steps import dense_lu_solve_steps
from ...solvers.sparse_direct import scipy_available
from .bem3d import CHUNK_VALUES, DUFFY_POINTS, NEAR_FACTOR, NEAR_LEVEL
from .bem3d_field import NEAR_CAPACITY_PER_PANEL, NEAR_PAIRS, PANEL_COLUMNS
from .solver_bem import FIELD_INFOS, STATE_NAMES
from .solver_bem3d import PLANES

TYPE_NAME = 'pressure_acoustics_bem_3d'   # = selftests_bem3d.TYPE_NAME (selftests never import this)
INSTANCE_NAME = 'pressure_acoustics_bem_3d'
_GRIDS = (TETRAHEDRON_MESH,)
_BODY_FEATURES = ('sound_hard_body', 'sound_soft_body', 'vibrating_body', 'impedance_body')
_DRIVE_FEATURES = ('incident_plane_wave', 'point_source', 'vibrating_body', 'sound_soft_body')
# recipe (uncalibrated): real flops of one kernel evaluation of bem3d.pair_sums_kernel (sincos, the four kernels and
# their sums) and the bytes a host core streams in its time (the kernel is arithmetic-bound, the cpu op prices bytes);
# FAR_DEGREE 4 = 6 points; near pairs per panel ~ pi NEAR_FACTOR^2 panels of area ~0.43 d^2 around it, each the analytic
# Laplace parts (~300 flops, ~60 float64 temporaries) plus 16 x 6 remainder points; complex values per (target, panel)
# pair of an assembly chunk: the two blocks, their products, the near test
_FAR_POINTS = 6
_KERNEL_FLOPS = 120.0
_KERNEL_BYTES = 64.0
_FIELD_FLOPS = 55.0             # float32 flops of one far point of bem3d_field's kernel, its share of the pair included
_FIELD_BYTES = 0.5              # bytes it reads: the rule point, shared by the 32 threads (points) of a warp
_CHUNK_ARRAYS = 8
_NEAR_PER_PANEL = math.pi * NEAR_FACTOR ** 2 / 0.43
_NEAR_POINTS = 4 ** NEAR_LEVEL * _FAR_POINTS
_LAPLACE_FLOPS, _LAPLACE_ARRAYS = 300.0, 60
_SELF_POINTS = 3 * DUFFY_POINTS ** 2
_FACE_AREA = math.sqrt(3.0) / 4.0   # x h^2: an equilateral face of edge h
# fluid elements (volume ~0.118 h^3) in the half ball of radius NEAR_FACTOR h on a panel of edge h = the element size
_NEAR_ELEMENTS = 2.0 * math.pi / 3.0 * NEAR_FACTOR ** 3 / 0.118
# solve-flow text of the gpu element field
_FIELD_PRECISION_TEXT = (' The many far panels of an element are summed in single precision (relative error about '
                         '1e-6), the panels close to it in double precision; a few elements are checked in double.')
# run-time item labels (the solve method names them)
_ASSEMBLY_ITEM = 'boundary matrix (kernel sums)'
_FIELD_ITEM = 'field at the element centroids'
# solve-flow equations (core.solve_method TeX subset)
_HELMHOLTZ_EXTERIOR = r'\nabla^{2} p + k^{2} p = 0, \qquad k = \frac{\omega}{c}'
_HELMHOLTZ_EXTERIOR_SYMBOLS = (
    (r'p', 'complex sound pressure amplitude [Pa] in the unbounded fluid: the pressure varies as Re(p e^(j omega t))'),
    (r'k, \omega, c', 'wavenumber [1/m], angular frequency [rad/s] and speed of sound [m/s]'))
_REPRESENTATION = (r'p(\mathbf{x}) = p_{0}(\mathbf{x}) + \sum_{j} \left( p_{j} \int_{j} \frac{\partial G}{\partial n} '
                   r'\, dS - q_{j} \int_{j} G \, dS \right), \qquad G = \frac{e^{-j k r}}{4 \pi r}')
_REPRESENTATION_SYMBOLS = (
    (r'p_{0}', 'the incident wave alone, as if there were no bodies'),
    (r'p_{j}, q_{j}', 'pressure on panel j and its derivative along the normal n'),
    (r'G', 'the wave of a point source at the distance r'))
_PANEL_SYSTEM = r'\mathbf{A}\,\mathbf{u} = \mathbf{b}, \qquad A_{ij} = \text{the wave of panel } j \text{ at panel } i'
_PANEL_SYSTEM_SYMBOLS = (
    (r'\mathbf{u}', 'the unknown of every panel: its pressure, or the derivative along the normal where the pressure '
                    'is given'),
    (r'\mathbf{b}', 'the incident wave and the given pressures or velocities on the panels'))

_SETTINGS = (
    Param('density', 'float', 1.2, label='Fluid density', unit='kg/m^3', min=0.0, min_exclusive=True,
          help='Density rho of the homogeneous fluid around the bodies (air 1.2, water 998).',
          tip='Density of the surrounding fluid.'),
    Param('sound_speed', 'float', 343.0, label='Sound speed', unit='m/s', min=0.0, min_exclusive=True,
          help='Sound speed c of the homogeneous fluid around the bodies (air 343, water 1480).',
          tip='Speed of sound in the surrounding fluid.'),
    Param('panel_refinement', 'int', 1, label='Panel refinement', min=0, max=3,
          help='Each mesh face of a body surface is split into 4^level flat panels on the (curved, P2 geometry_order'
               ' 2) face: the boundary resolution independent of the element size; constant pressure per panel, '
               'error ~ panel size^2. Dense memory grows as 16^level, the solve as 64^level: keep about 6 or more '
               'panels per wavelength (work counter min_panels_per_wavelength).',
          tip='Splits each surface triangle of the bodies into 4, 16 or 64 smaller panels.'),
    Param('burton_miller', 'bool', True, label='Burton-Miller',
          help='Combine the conventional and the hypersingular integral equations (alpha = -j / k): unique at every '
               'frequency. Off: the conventional equation alone, wrong near the interior resonances of the bodies '
               '(a sphere of radius a: k a = pi, 2 pi, 4.49, ...).',
          tip='Keep on: removes the false resonances of the plain formulation.'),
    Param('field_output', 'bool', True, label='Field on the mesh',
          help='Evaluate the pressure at every fluid element centroid for display (elements x panels kernel sums per '
               'shown frequency; on the gpu in single precision, about 1e-6 of the peak, held against double at a few '
               'elements); off: probes and far fields only.',
          tip='Compute the pressure map on the mesh elements.'),
)


def _phase(values, name='phase'):
    return cmath.exp(1j * math.radians(values[name]))


_PHASE_PARAM = Param('phase', 'float', 0.0, label='Phase', unit='deg', help='Phase of this drive in degrees.',
                     tip='Phase shift of this drive.')
_SOFT_PARAMS = (Param('pressure', 'float', 0.0, label='Surface pressure', unit='Pa',
                      help='Pressure held on the surface (0: a pressure-release body).',
                      tip='Pressure on the surface.'),
                _PHASE_PARAM)
_VIBRATING_PARAMS = (Param('normal_velocity', 'float', 1e-3, label='Normal velocity', unit='m/s',
                           help='Normal velocity amplitude of the surface, positive out of the body into the fluid '
                                '(a pulsating body).', tip='Outward surface velocity amplitude.'),
                     _PHASE_PARAM)
_IMPEDANCE_PARAMS = (Param('impedance', 'float', 415.0, label='Surface impedance', unit='Pa s/m', min=0.0,
                           min_exclusive=True,
                           help='Locally reacting normal impedance Z = p / v into the body (rho c of the fluid: '
                                'absorbs a wave arriving straight on).', tip='Normal impedance of the surface.'),)
_PLANE_WAVE_PARAMS = (Param('amplitude', 'float', 1.0, label='Amplitude', unit='Pa', help='Pressure amplitude.',
                            tip='Pressure amplitude of the incoming wave.'),
                      Param('theta', 'float', 0.0, label='Polar angle', unit='deg',
                            help='Travel direction d = (sin theta cos phi, sin theta sin phi, cos theta): theta from '
                                 '+z (0: the wave travels along +z, p_inc = A exp(-j k z)).',
                            tip='Angle of the travel direction from the z axis.'),
                      Param('phi', 'float', 0.0, label='Azimuth', unit='deg',
                            help='Azimuth of the travel direction from +x toward +y.',
                            tip='Angle of the travel direction around the z axis, from x toward y.'),
                      _PHASE_PARAM)
_POINT_SOURCE_PARAMS = (Param('flow_rate', 'float', 1e-5, label='Flow rate', unit='m^3/s',
                              help='Volume flow rate Q of a monopole: p = j omega rho Q exp(-j k r) / (4 pi r).',
                              tip='Volume of fluid the source pushes out per second (amplitude).'),
                        _PHASE_PARAM)
_FAR_FIELD_PARAMS = (Param('plane', 'choice', 'xz', label='Plane', choices=PLANES,
                           help="Plane of the directions: 'xy' angle from +x toward +y, 'xz' from +z toward +x, 'yz' "
                                'from +z toward +y (the polar angle theta of a wave along +z in the last two).',
                           tip='Plane in which the directivity is sampled.'),
                     Param('n_angles', 'int', 360, label='Angles', min=1, max=100_000,
                           help='Directions evenly spaced over [0, 360) deg.', tip='Number of directions.'))


def _make_body_apply(kind, value_of):
    def apply(ctx, solver, feature_spec, values, selection):
        solver.add_body(to_host(ctx.domain_mask(selection.entities)), kind, value_of(values))
        return None
    return apply


def _single_point(feature_spec, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"feature '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return selection.objects[0]


def _apply_plane_wave(ctx, solver, feature_spec, values, selection):
    theta, phi = math.radians(values['theta']), math.radians(values['phi'])
    solver.add_plane_wave(values['amplitude'] * _phase(values),
                          (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)))
    return None


def _apply_point_source(ctx, solver, feature_spec, values, selection):
    solver.add_point_source(ctx.point_position(_single_point(feature_spec, selection)),
                            values['flow_rate'] * _phase(values))
    return None


def _apply_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_frequency_probe(ctx.point_position(_single_point(feature_spec, selection)),
                                      label=f'Pressure at {feature_spec.name}')


def _probe_result(session, solver, record, feature_spec, options):
    return harmonic_probe_result(record)


def _apply_far_field(ctx, solver, feature_spec, values, selection):
    return solver.add_far_field(values['plane'], values['n_angles'], label=f'Far field {feature_spec.name}')


def _far_field_result(session, solver, record, feature_spec, options):
    return record.result(options)


def _create(ctx, physics_spec, values):
    from .solver_bem3d import PressureAcousticsBEMPhysics3D   # lazy: solver code at create only
    return PressureAcousticsBEMPhysics3D(ctx.domain, density=values['density'], sound_speed=values['sound_speed'],
                                         panel_refinement=values['panel_refinement'],
                                         burton_miller=values['burton_miller'], field_output=values['field_output'],
                                         linear_solver=ctx.solvers(physics_spec.name).get('linear'))


# ---- validation (CPU only) ----
def _validate(vctx, physics_spec, settings_values):
    """A body and a drive; scipy on the host (the dense LU)."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = []
    enabled = [feature.type for feature in physics_spec.features if feature.enabled]
    if not any(kind in _BODY_FEATURES for kind in enabled):
        issues.append(Issue('error', path, 'no body: select the scattering or radiating domains with sound_hard_body, '
                                           'sound_soft_body, vibrating_body or impedance_body'))
    if not any(kind in _DRIVE_FEATURES for kind in enabled):
        issues.append(Issue('warning', path, 'nothing drives the field: add an incident_plane_wave, a point_source, a '
                                             'vibrating_body or a sound_soft_body with a pressure'))
    if not scipy_available():
        issues.append(Issue('error', path, 'pressure_acoustics_bem_3d factorises the dense matrix with scipy, which '
                                           'is not installed: pip install scipy'))
    return issues


def _validate_body(vctx, physics_spec, feature_spec, values):
    if feature_spec.selection and 'all' in feature_spec.selection:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      "a body cannot be 'all': the fluid around it is the unbounded exterior; select the body domains")]
    return []


# ---- estimates ----
def _body_area(context) -> float:
    """Upper bound [m^2] of the body surfaces: per selected domain object of the body features its sphere area, else
    its bounding-box surface (0 when the geometry does not resolve: validate reports it)."""
    from ...model.geometry import domain_object_boxes, domain_size_z, resolve_geometry, z_extent
    spec = context.spec
    try:
        shapes = resolve_geometry(spec, context.parameters, errors={})
    except (ValueError, KeyError, TypeError):
        return 0.0
    lists = [feature.selection for feature in context.physics_spec.features
             if feature.enabled and feature.type in _BODY_FEATURES]
    size_z = domain_size_z(spec, context.parameters)
    total, seen = 0.0, set()
    for name, (x0, y0, x1, y1) in domain_object_boxes(spec, shapes, lists, skip_all=True):
        if name in seen:
            continue
        seen.add(name)
        shape = shapes[name]
        if shape.kind == 'sphere':
            total += 4.0 * math.pi * float(shape.values['r']) ** 2
            continue
        z0, z1 = z_extent(name, shapes)
        if not (math.isfinite(z0) and math.isfinite(z1)):
            z0, z1 = 0.0, size_z
        a, b, c = x1 - x0, y1 - y0, max(z1 - z0, 0.0)
        total += 2.0 * (a * b + b * c + c * a)
    return total


def _panel_count(settings_values, mesh, context) -> float:
    """Panels bound: 4^panel_refinement x the body surface bound / the face area at the smallest element size."""
    spacing = float(getattr(mesh, 'dx_min', 0.0) or 0.0)
    area = _body_area(context)
    if not (spacing > 0.0 and area > 0.0):
        return 0.0
    return 4.0 ** settings_values['panel_refinement'] * area / (_FACE_AREA * spacing * spacing)


def _solve_method(panels, precision, labels, field_output, on_gpu) -> SolveMethod:
    """The solve steps of one frequency (panels: the bounded count) over the memory `labels` of _memory_estimate."""
    assemble = MethodStep(
        'assemble', 'Build the full matrix at each frequency',
        f'Every one of the about {int(panels):,} surface panels feels the sound of every other one. Each pair gives '
        'one entry: the wave between them, added up over 6 points of the panel; near pairs and the panel itself are '
        'integrated exactly where the wave varies strongly.',
        creates=labels['assemble'], work=(_ASSEMBLY_ITEM,), equation=_PANEL_SYSTEM, symbols=_PANEL_SYSTEM_SYMBOLS)
    factorise, solve = dense_lu_solve_steps(
        'linear', {'precision': precision}, unknowns=panels, factorised='at each frequency', factor=labels['factor'],
        solution='One solve gives the sound pressure and its normal derivative on every panel.')
    fields = MethodStep(
        'fields', 'Evaluate the field around the bodies',
        'The sound at the probes and far away' + (', and at every mesh element of a shown frequency,' if field_output
                                                  else '') + ' is the sum of the waves of all panels: no further '
        'equation is solved.' + (_FIELD_PRECISION_TEXT if field_output and on_gpu else ''),
        creates=labels['fields'], work=(_FIELD_ITEM,) if field_output else (), equation=_REPRESENTATION,
        symbols=_REPRESENTATION_SYMBOLS)
    return SolveMethod((assemble, factorise, solve, fields),
                       set_up='The build cuts the surfaces of the bodies into flat panels, one pressure value each.',
                       equation=_HELMHOLTZ_EXTERIOR, symbols=_HELMHOLTZ_EXTERIOR_SYMBOLS)


def _near_field_pairs(settings_values, mesh, panels) -> float:
    """(element centroid, panel) pairs of an element field that take the near integration (uncalibrated)."""
    per_panel = _NEAR_ELEMENTS / 8.0 ** settings_values['panel_refinement']   # the panel edge halves per level
    return panels * min(per_panel, float(mesh.n_elements))


def _field_items(settings_values, mesh, on_gpu, panels, chunk) -> tuple:
    """((label, bytes), ...) of an element field evaluation: on the gpu bem3d_field's float32 inputs, near list and
    near batch, on the cpu the kernel chunk of field_values."""
    points = 'element field points and values', int(mesh.n_elements) * (6 * FLOAT64_BYTES + 6 * FLOAT32_BYTES)
    if not on_gpu:
        return points, ('element field chunk temporaries', chunk)
    near = _near_field_pairs(settings_values, mesh, panels)
    inputs = panels * (PANEL_COLUMNS + 4 * _FAR_POINTS) * FLOAT32_BYTES
    listed = 2 * FLOAT32_BYTES * max(NEAR_CAPACITY_PER_PANEL * panels, near)
    return points, ('element field panels and near-pair list', int(inputs + listed)), (
        'element field near-pair batch', int(_LAPLACE_ARRAYS * FLOAT64_BYTES * min(near, NEAR_PAIRS)))


def _memory_estimate(settings_values, mesh, context):
    """Per-element state; per frequency solve the one dense complex matrix with the Duffy self points and the chunk
    temporaries of the kernel sums, then the matrix with its LU: in place (double), or beside it in complex64 when that
    fits (mixed: solvers.dense_lu, 16 -> 24 n^2 bytes), and the element field arrays of a shown frequency (run backend,
    bounded panel count, uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return MemoryEstimate()
    panels = _panel_count(settings_values, mesh, context)
    dense = int(COMPLEX128_BYTES * panels * panels)
    pairs = min(CHUNK_VALUES, panels * panels)
    chunk = int(_CHUNK_ARRAYS * COMPLEX128_BYTES * pairs
                + _LAPLACE_ARRAYS * FLOAT64_BYTES * min(pairs, pairs / max(panels, 1.0) * _NEAR_PER_PANEL))
    duffy = int(panels * _SELF_POINTS * (4 * FLOAT64_BYTES + 2 * COMPLEX128_BYTES))
    mixed = linear_solver_mixed(context)
    on_gpu = solver_backend(context.spec) == 'gpu'
    factor = solver_item('linear', 'dense matrix and its complex64 LU (without room for it: LU in place)' if mixed
                         else 'dense matrix, its LU in place')
    assembly = (('dense boundary matrix (bounded panels)', dense), ('self-panel Duffy points', duffy),
                ('kernel chunk temporaries', chunk))
    field = _field_items(settings_values, mesh, on_gpu, panels, chunk) if settings_values['field_output'] else ()
    room_sized = ()
    if mixed and dense:   # units of the complex64 factor: 2 = the matrix alone, 3 with the factor (its room rule)
        room_sized = (RoomSized(factor, dense // 2, 3, 3.0 / (2.0 + SINGLE_ROOM_FACTOR)),)
    method = _solve_method(panels, 'mixed' if mixed else 'double',
                           {'assemble': tuple(label for label, _ in assembly), 'factor': (factor,),
                            'fields': tuple(label for label, _ in field)},
                           settings_values['field_output'], on_gpu)
    return MemoryEstimate.from_items(
        ((f'element state ({len(STATE_NAMES)} x float32)', len(STATE_NAMES) * FLOAT32_BYTES * int(mesh.n_elements)),),
        transient_items=[*(('boundary matrix', label, size) for label, size in assembly),
                         ('dense solve', factor, dense),
                         *(('element field', label, size) for label, size in field)],
        room_sized=room_sized, methods=(method,))


def _time_estimate(settings_values, mesh, context):
    """Per frequency the far kernel sums (panels^2 x 6 points) and the near pairs (analytic Laplace parts and composite
    remainders), the 'linear' role's dense solve on the run backend, and per shown frequency the field at the fluid
    element centroids (elements x panels x 6, in float32 on the gpu, and its near pairs) (bounded panel count,
    uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return te.TimeEstimate(not_estimated=('pressure_acoustics_bem_3d on a rectangular-cell or triangle mesh',))
    sweep = frequency_sweep_counts(context)
    panels = _panel_count(settings_values, mesh, context)
    if not panels:
        return te.TimeEstimate(not_estimated=('pressure_acoustics_bem_3d panels (no body surface or element size)',))

    def counter(name):
        return 'solvers', context.name, 'counters', name
    pairs = panels * panels * _FAR_POINTS + panels * _NEAR_PER_PANEL * _NEAR_POINTS
    flops = _KERNEL_FLOPS * pairs + _LAPLACE_FLOPS * panels * _NEAR_PER_PANEL
    items = [te.TimeItem(_ASSEMBLY_ITEM, 'assembly', sweep['solves'], sweep['solves_kind'],
                         (te.Elementwise(_KERNEL_BYTES * pairs, COMPLEX128_BYTES * 2.0 * panels * panels, numba=True,
                                         flops=flops, flop_bytes=8), numpy_calls(200)),
                         counter=counter('frequency_solves'), seconds_counter=counter('assembly_seconds'))]
    solve = context.solver_work('linear', unknowns=panels, nnz=panels * panels, value_bytes=COMPLEX128_BYTES,
                                solves=sweep['solves'], solves_kind=sweep['solves_kind'],
                                factorizations=sweep['solves'], factorizations_kind=sweep['solves_kind'])
    if settings_values['field_output']:
        field_pairs = float(mesh.n_elements) * panels * _FAR_POINTS
        near = _near_field_pairs(settings_values, mesh, panels)
        far = (te.Elementwise(_FIELD_BYTES * field_pairs, COMPLEX128_BYTES * float(mesh.n_elements),
                              flops=_FIELD_FLOPS * field_pairs, flop_bytes=4) if context.backend == 'gpu'
               else te.Elementwise(_KERNEL_BYTES * field_pairs, COMPLEX128_BYTES * float(mesh.n_elements), numba=True))
        near_flops = (_LAPLACE_FLOPS + _KERNEL_FLOPS * _NEAR_POINTS) * near
        near_bytes = _LAPLACE_ARRAYS * FLOAT64_BYTES * near
        items.append(te.TimeItem(_FIELD_ITEM, 'solve', sweep['field_points'], 'bounded',
                                 (far, te.Elementwise(near_bytes + _KERNEL_BYTES * _NEAR_POINTS * near, near_bytes,
                                                      flops=near_flops, flop_bytes=8), numpy_calls(60)),
                                 counter=counter('field_evaluations'), seconds_counter=counter('field_seconds')))
    return te.combine((te.TimeEstimate(tuple(items)), solve))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind == TETRAHEDRON_MESH:
        return ('Boundary elements on the surfaces of the selected bodies (constant pressure per flat panel); the mesh '
                'elements only show the field. Use geometry order 2 for curved bodies.', [])
    if mesh_kind in FREE_MESH_KINDS:
        return 'Needs a tetrahedron mesh (3D).', ['triangle meshes are not supported (use pressure_acoustics_bem)']
    return 'Needs a tetrahedron mesh (3D).', ['rectangular-cell meshes are not supported']


_BODY_TEXT = ('The surface of the selected domains (every face between them and the fluid, split into '
              '4^panel_refinement panels) is a boundary of the unbounded fluid; the domains must be closed inside the '
              'window. The later body feature wins a domain.')
_FEATURES = (
    FeatureType('sound_hard_body', 'Sound hard body', 'domain_condition', 'domain', apply=_make_body_apply(
                    'hard', lambda values: 0.0), validate=_validate_body, grids=_GRIDS,
                summary='A rigid body that scatters sound.',
                description=f'dp/dn = 0 on the surface. {_BODY_TEXT}'),
    FeatureType('sound_soft_body', 'Sound soft body', 'domain_condition', 'domain', params=_SOFT_PARAMS,
                apply=_make_body_apply('soft', lambda values: values['pressure'] * _phase(values)),
                validate=_validate_body, grids=_GRIDS,
                summary='A pressure-release body (a bubble), or one whose surface pressure is given.',
                description=f'p = p0 exp(j phase) on the surface (0 by default). {_BODY_TEXT}'),
    FeatureType('vibrating_body', 'Vibrating body', 'domain_condition', 'domain', params=_VIBRATING_PARAMS,
                apply=_make_body_apply('velocity', lambda values: values['normal_velocity'] * _phase(values)),
                validate=_validate_body, grids=_GRIDS,
                summary='A body whose surface moves in and out with a given velocity and radiates sound.',
                description='dp/dn = -j omega rho v_n, v_n out of the body (a pulsating sphere of radius a: p = rho c '
                            f'v_n (a / r) j k a / (1 + j k a) exp(-j k (r - a))). {_BODY_TEXT}'),
    FeatureType('impedance_body', 'Impedance body', 'domain_condition', 'domain', params=_IMPEDANCE_PARAMS,
                apply=_make_body_apply('impedance', lambda values: values['impedance']), validate=_validate_body,
                grids=_GRIDS,
                summary='A body with a sound-absorbing surface given by its impedance.',
                description=f'dp/dn = j omega rho p / Z (Z = p / v into the body). {_BODY_TEXT}'),
    FeatureType('incident_plane_wave', 'Incident plane wave', 'source', None, params=_PLANE_WAVE_PARAMS,
                apply=_apply_plane_wave, grids=_GRIDS,
                summary='A plane sound wave arriving from far away, scattered by the bodies.',
                description='p_inc = A exp(j phase) exp(-j k d . x) (x absolute: the phase is referenced to the model '
                            'origin); probes and fields show the total p and the scattered p_s, far fields the '
                            'scattered part.'),
    FeatureType('point_source', 'Point source', 'source', 'point', params=_POINT_SOURCE_PARAMS,
                object_kinds=('point',), max_entities=1, apply=_apply_point_source, validate=validate_points_inside,
                grids=_GRIDS,
                summary='A small pulsating source at a point.',
                description='p_inc = j omega rho Q exp(-j k r) / (4 pi r) exp(j phase); must lie in the fluid (its own '
                            'field is incident: far fields show only the bodies\' scattered part).'),
    FeatureType('frequency_probe', 'Pressure probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='xy', apply=_apply_probe, result=_probe_result, validate=validate_points_inside,
                grids=_GRIDS,
                summary='Records the complex sound pressure at a point at every frequency.',
                description='Series p_re, p_im, p_abs, p_phase (total) and p_s_* (scattered) [Pa] vs frequency [Hz], '
                            'evaluated from the boundary solution (exact representation, no mesh interpolation); 0 '
                            'inside a body.'),
    FeatureType('far_field', 'Far-field directivity', 'monitor', None, params=_FAR_FIELD_PARAMS, result_kind='xy',
                apply=_apply_far_field, result=_far_field_result, grids=_GRIDS,
                summary='The radiated or scattered sound far from the bodies, per direction in a plane.',
                description='Far-field amplitude F(d) of the scattered / radiated part, p_s -> F(d) exp(-j k r) / r, '
                            'about the area-weighted centroid x0 of the body surfaces (bem3d header). Series '
                            'p_far_abs / _re / _im [Pa m] and level_db (re the maximum) vs angle [deg] of the last '
                            'solved frequency (option frequency_index picks another); extras frequency, frequencies, '
                            'plane, reference_point.'),
)

# the dense complex system of one frequency; 'mixed' stays opt-in until its time and accuracy are measured
# (profiler_solver_acoustic_bem_3d --kernels). Automatic on the gpu: backend_defaults={'gpu': ('dense_lu', {'precision':
# 'mixed'})}
DENSE_LINEAR_ROLE = SolverRole('dense', 'dense_lu', precisions=('double', 'mixed'))

PRESSURE_ACOUSTICS_BEM_3D = PhysicsType(
    name=TYPE_NAME,
    label='Pressure Acoustics, boundary elements (3D)',
    default_instance_name=INSTANCE_NAME,
    family='',
    group='structural',
    summary='Sound radiated or scattered by bodies in an open, unbounded fluid, from their surfaces only: no '
            'absorbing layer needed. 3D.',
    description='3D exterior Helmholtz boundary elements (bem3d module header; exp(+j omega t), G = exp(-j k r) / (4'
                ' pi r)): constant pressure and flux on flat triangular panels on the body surfaces (mesh faces '
                'split 4^panel_refinement times on the curved P2 face), centroid collocation, the Burton-Miller '
                'combination (alpha = -j / k) with analytic Laplace parts of the singular / near-singular integrals '
                '(the hypersingular self term as the Hadamard finite part), one dense solve per frequency_response '
                'frequency on the run backend (role linear, solver dense_lu: precision double, or mixed on opt-in); '
                'incident plane waves and point sources; the field at '
                'probe points (the exact boundary representation), the far-field directivity in a plane and the '
                'field at the fluid element centroids for display (float32 far panels on the gpu, checked against '
                'float64). The fluid is homogeneous (settings density, '
                'sound_speed) and unbounded: the window and its outer faces are no boundary, bodies must be closed '
                'inside it. Not here: axisymmetric (r, z) boundary elements (ring kernels with elliptic integrals '
                'per azimuthal order: refused, solve the full 3D body), a fast multipole or H-matrix (dense only: '
                'memory ~ 16 n^2 bytes for n panels, 24 n^2 in mixed precision), interior or half-space problems, '
                'couplings, reduced sweeps.',
    settings=_SETTINGS,
    features=_FEATURES,
    state_fields=tuple(FIELD_INFOS[name] for name in STATE_NAMES),
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(FREQUENCY_RESPONSE_STUDY,),
    default_study={'type': FREQUENCY_RESPONSE_STUDY,
                   'settings': {'frequency_start': 100.0, 'frequency_stop': 1000.0, 'n_frequencies': 10}},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    dimensions=(3,),
    solver_roles={'linear': DENSE_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # the dense assembly, LU and field on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    from .selftests_bem3d import BEM3D_SELFTEST_CASES
    return BEM3D_SELFTEST_CASES


def register(registry):
    """The pressure_acoustics_bem_3d type, then its selftest loader."""
    registry.register_physics(PRESSURE_ACOUSTICS_BEM_3D)
    registry.register_selftests(_selftest_cases)
