"""Model-layer definition of the 'pressure_acoustics_bem' physics type (2D exterior radiation and scattering by
boundary elements on the outlines of selected bodies of a triangle mesh: settings, body / incident / probe features,
validation, estimates) and its selftest loader; registered by physics/acoustics/definition.register."""
import cmath
import math

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import FREE_MESH_KINDS, TRIANGLE_MESH
from ...core.harmonic_probe import harmonic_probe_result
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT32_BYTES, MemoryEstimate
from ...model.definition_helpers import face_conflicts, frequency_sweep_counts, numpy_calls, validate_points_inside
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.sparse_direct import scipy_available
from .bem2d import CHUNK_VALUES, FAR_POINTS, NEAR_FACTOR, NEAR_POINTS, NEAR_SUBPANELS
from .solver_bem import FIELD_INFOS, STATE_NAMES

TYPE_NAME = 'pressure_acoustics_bem'   # = selftests_bem.TYPE_NAME (selftests never import this)
INSTANCE_NAME = 'pressure_acoustics_bem'
_GRIDS = (TRIANGLE_MESH,)
_BODY_FEATURES = ('sound_hard_body', 'sound_soft_body', 'vibrating_body', 'impedance_body')
_DRIVE_FEATURES = ('incident_plane_wave', 'line_source', 'vibrating_body', 'sound_soft_body')
_MIN_PANELS_PER_WAVELENGTH = 8.0   # resolution warning (constant panels: ~1 % at 8, error ~ h^2)
# run-time recipe (uncalibrated): real flops of one kernel evaluation around its Bessel functions (te.BesselFunctions),
# counted from bem2d._kernels (a division or square root te.DIVISION_FLOPS): the distance, the two Hankel functions and
# the S, D sums of a field point; + the K', H sums of a boundary matrix; the complex values its unfused array operations
# read and write (launches: the operations); the complex arrays of a chunk held at once; a dense complex LU is 8/3 n^3
# real flops
_FIELD_KERNEL_FLOPS, _FIELD_KERNEL_VALUES, _FIELD_KERNEL_LAUNCHES = 75.0, 30, 27
_MATRIX_KERNEL_FLOPS, _MATRIX_KERNEL_VALUES, _MATRIX_KERNEL_LAUNCHES = 230.0, 71, 55
_NEAR_PER_PANEL = 2.0 * NEAR_FACTOR   # panels closer than NEAR_FACTOR lengths on a smooth outline, both sides
_KERNEL_ARRAYS = 12
_LU_FLOPS = 8.0 / 3.0
_DENSE_COPIES = 3        # A_p, A_q and the combined matrix of a solve (the LU works on a copy of the last: +1)

_SETTINGS = (
    Param('density', 'float', 1.2, label='Fluid density', unit='kg/m^3', min=0.0, min_exclusive=True,
          help='Density rho of the homogeneous fluid around the bodies (air 1.2, water 998).',
          tip='Density of the surrounding fluid.'),
    Param('sound_speed', 'float', 343.0, label='Sound speed', unit='m/s', min=0.0, min_exclusive=True,
          help='Sound speed c of the homogeneous fluid around the bodies (air 343, water 1480).',
          tip='Speed of sound in the surrounding fluid.'),
    Param('panels_per_edge', 'int', 2, label='Panels per mesh edge', min=1, max=16,
          help='Each mesh edge of a body outline is cut into this many straight panels along the (curved, P2) edge: '
               'the boundary resolution independent of the element size; constant pressure per panel, error ~ '
               'panel length^2.',
          tip='Boundary panels per mesh edge on the body outlines.'),
    Param('burton_miller', 'bool', True, label='Burton-Miller',
          help='Combine the conventional and the hypersingular integral equations (alpha = -j / k): unique at every '
               'frequency. Off: the conventional equation alone, wrong near the interior resonances of the bodies.',
          tip='Keep on: removes the false resonances of the plain formulation.'),
    Param('field_output', 'bool', True, label='Field on the mesh',
          help='Evaluate the pressure at every fluid element centroid for display (elements x panels kernel sums per '
               'shown frequency); off: probes only.',
          tip='Compute the pressure map on the mesh elements.'),
)


def _phase(values, name='phase'):
    return cmath.exp(1j * math.radians(values[name]))


_PHASE_PARAM = Param('phase', 'float', 0.0, label='Phase', unit='deg', help='Phase of this drive in degrees.',
                     tip='Phase shift of this drive.')
_SOFT_PARAMS = (Param('pressure', 'float', 0.0, label='Surface pressure', unit='Pa',
                      help='Pressure held on the outline (0: a pressure-release body).', tip='Pressure on the outline.'),
                _PHASE_PARAM)
_VIBRATING_PARAMS = (Param('normal_velocity', 'float', 1e-3, label='Normal velocity', unit='m/s',
                           help='Normal velocity amplitude of the outline, positive out of the body into the fluid '
                                '(a pulsating body).', tip='Outward surface velocity amplitude.'),
                     _PHASE_PARAM)
_IMPEDANCE_PARAMS = (Param('impedance', 'float', 415.0, label='Surface impedance', unit='Pa s/m', min=0.0,
                           min_exclusive=True,
                           help='Locally reacting normal impedance Z = p / v into the body (rho c of the fluid: '
                                'absorbs a wave arriving straight on).', tip='Normal impedance of the surface.'),)
_PLANE_WAVE_PARAMS = (Param('amplitude', 'float', 1.0, label='Amplitude', unit='Pa', help='Pressure amplitude.',
                            tip='Pressure amplitude of the incoming wave.'),
                      Param('angle', 'float', 0.0, label='Direction', unit='deg',
                            help='Travel direction, counter-clockwise from +x.', tip='Direction the wave travels.'),
                      _PHASE_PARAM)
_LINE_SOURCE_PARAMS = (Param('flow_rate', 'float', 1e-4, label='Flow rate', unit='m^2/s',
                             help='Volume flow rate Q per metre of depth: p = (omega rho Q / 4) H0^(2)(k r).',
                             tip='Volume flow rate per metre.'),
                       _PHASE_PARAM)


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
    angle = math.radians(values['angle'])
    solver.add_plane_wave(values['amplitude'] * _phase(values), (math.cos(angle), math.sin(angle)))
    return None


def _apply_line_source(ctx, solver, feature_spec, values, selection):
    solver.add_line_source(ctx.point(_single_point(feature_spec, selection)), values['flow_rate'] * _phase(values))
    return None


def _apply_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_frequency_probe(ctx.point(_single_point(feature_spec, selection)),
                                      label=f'Pressure at {feature_spec.name}')


def _probe_result(session, solver, record, feature_spec, options):
    return harmonic_probe_result(record)


def _create(ctx, physics_spec, values):
    from .solver_bem import PressureAcousticsBEMPhysics   # lazy: solver code at create only
    return PressureAcousticsBEMPhysics(ctx.domain, density=values['density'], sound_speed=values['sound_speed'],
                                       panels_per_edge=values['panels_per_edge'],
                                       burton_miller=values['burton_miller'], field_output=values['field_output'])


# ---- validation (CPU only) ----
def _validate(vctx, physics_spec, settings_values):
    """A body and a drive; scipy on the host; 3D refused (dimensions); the panel resolution at the highest frequency
    (the mesh's element size / panels_per_edge against the wavelength)."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = face_conflicts(vctx, physics_spec, _BODY_FEATURES, path, holds=lambda feature: True)
    enabled = [feature.type for feature in physics_spec.features if feature.enabled]
    if not any(kind in _BODY_FEATURES for kind in enabled):
        issues.append(Issue('error', path, 'no body: select the scattering or radiating domains with sound_hard_body, '
                                           'sound_soft_body, vibrating_body or impedance_body'))
    if not any(kind in _DRIVE_FEATURES for kind in enabled):
        issues.append(Issue('warning', path, 'nothing drives the field: add an incident_plane_wave, a line_source, a '
                                             'vibrating_body or a sound_soft_body with a pressure'))
    if not scipy_available():
        issues.append(Issue('error', path, 'pressure_acoustics_bem evaluates Hankel functions with scipy, which is '
                                           'not installed: pip install scipy'))
    return issues


def _validate_body(vctx, physics_spec, feature_spec, values):
    if feature_spec.selection and 'all' in feature_spec.selection:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      "a body cannot be 'all': the fluid around it is the unbounded exterior; select the body domains")]
    return []


# ---- estimates ----
def _panel_count(settings_values, mesh, context) -> float:
    """panels_per_edge x the outline edges of the selected bodies: counted on the built mesh (edges shared by touching
    bodies twice), before it their bounding-box perimeters / the smallest element size (0: geometry not resolved)."""
    from ...model.geometry import domain_object_boxes, resolve_geometry
    spacing = float(getattr(mesh, 'dx_min', 0.0) or 0.0)
    if not spacing > 0.0:
        return 0.0
    spec = context.spec
    try:
        shapes = resolve_geometry(spec, context.parameters, errors={})
    except (ValueError, KeyError, TypeError):   # reported by validate
        return 0.0
    body_selections = [feature.selection for feature in context.physics_spec.features
                       if feature.enabled and feature.type in _BODY_FEATURES]
    body_boxes = dict(domain_object_boxes(spec, shapes, body_selections, skip_all=True))
    outline_edges = sum(mesh.outline_edges.get(name, 2.0 * ((x1 - x0) + (y1 - y0)) / spacing)
                        for name, (x0, y0, x1, y1) in body_boxes.items())
    return float(settings_values['panels_per_edge']) * outline_edges


def _memory_estimate(settings_values, mesh, context):
    """Per-element state; per frequency solve the dense complex A_p, A_q and the combined matrix (+ the solver's LU
    copy) and the chunk temporaries of the kernel sums on the run backend (panels: _panel_count, uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return MemoryEstimate()
    panels = _panel_count(settings_values, mesh, context)
    dense = int((_DENSE_COPIES + 1) * COMPLEX128_BYTES * panels * panels)
    values = panels * panels * FAR_POINTS
    if settings_values['field_output']:
        values = max(values, float(mesh.n_elements) * panels * FAR_POINTS)
    chunk = int(_KERNEL_ARRAYS * COMPLEX128_BYTES * min(CHUNK_VALUES, values))
    return MemoryEstimate.from_items(
        ((f'element state ({len(STATE_NAMES)} x float32)', len(STATE_NAMES) * FLOAT32_BYTES * int(mesh.n_elements)),),
        transient_items=(('frequency solve', 'dense boundary matrices and LU', dense),
                         ('frequency solve', 'kernel chunk temporaries', chunk)))


def _time_estimate(settings_values, mesh, context):
    """Per frequency the kernel sums of the boundary matrices (panels^2 x FAR_POINTS evaluations + the composite rule of
    the near pairs), the dense LU and solve on the run backend, and per shown frequency the field at the fluid element
    centroids (elements x panels x FAR_POINTS; near pairs not counted) (uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return te.TimeEstimate(not_estimated=('pressure_acoustics_bem on a rectangular-cell or tetrahedron mesh',))
    sweep = frequency_sweep_counts(context)
    panels = _panel_count(settings_values, mesh, context)
    if not panels:
        return te.TimeEstimate(not_estimated=('pressure_acoustics_bem panels (no body outline or element size)',))
    seconds = ('solvers', context.name, 'counters', 'solve_seconds')
    pairs = panels * (panels * FAR_POINTS + _NEAR_PER_PANEL * NEAR_SUBPANELS * NEAR_POINTS)
    far_chunks = math.ceil(panels * panels * FAR_POINTS / CHUNK_VALUES)
    assemble = te.TimeItem('boundary matrices (kernel sums) and dense solve', 'solve', sweep['solves'],
                           sweep['solves_kind'],
                           (te.Elementwise(_MATRIX_KERNEL_VALUES * COMPLEX128_BYTES * pairs,
                                           COMPLEX128_BYTES * 3.0 * panels * panels,
                                           launches=2 * _MATRIX_KERNEL_LAUNCHES * far_chunks,   # far and near pairs
                                           flops=_MATRIX_KERNEL_FLOPS * pairs, flop_bytes=8),
                            _hankel_evaluations(pairs), te.DenseFlops(_LU_FLOPS * panels ** 3), numpy_calls(60)),
                           counter=('solvers', context.name, 'counters', 'frequency_solves'), seconds_counter=seconds)
    items = [assemble]
    if settings_values['field_output']:
        field_pairs = float(mesh.n_elements) * panels * FAR_POINTS
        items.append(te.TimeItem('field at the element centroids', 'solve', sweep['field_points'], 'bounded',
                                 (te.Elementwise(_FIELD_KERNEL_VALUES * COMPLEX128_BYTES * field_pairs,
                                                 COMPLEX128_BYTES * float(mesh.n_elements),
                                                 launches=_FIELD_KERNEL_LAUNCHES * math.ceil(
                                                     field_pairs / CHUNK_VALUES),
                                                 flops=_FIELD_KERNEL_FLOPS * field_pairs, flop_bytes=8),
                                  _hankel_evaluations(field_pairs), numpy_calls(40)),
                                 counter=('solvers', context.name, 'counters', 'field_evaluations'),
                                 seconds_counter=('solvers', context.name, 'counters', 'field_seconds')))
        return te.TimeEstimate(tuple(items), not_estimated=('pressure_acoustics_bem near pairs of the element field',))
    return te.TimeEstimate(tuple(items))


def _hankel_evaluations(pairs) -> te.BesselFunctions:
    """H0 and H1 of `pairs` kernel evaluations in the chunks of bem2d (CHUNK_VALUES values each)."""
    return te.BesselFunctions(pairs, launches=max(1, math.ceil(pairs / CHUNK_VALUES)))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind == TRIANGLE_MESH:
        return ('Boundary elements on the outlines of the selected bodies (constant pressure per panel); the mesh '
                'elements only show the field.', [])
    if mesh_kind in FREE_MESH_KINDS:
        return 'Needs a triangle mesh (2D).', ['tetrahedron meshes are not supported']
    return 'Needs a triangle mesh (2D).', ['rectangular-cell meshes are not supported']


_BODY_TEXT = ('The outline of the selected domains (every edge between them and the fluid, cut into panels_per_edge '
              'panels) is a boundary of the unbounded fluid; the domains must be closed inside the window. Two '
              'body features on one domain are refused.')
_FEATURES = (
    FeatureType('sound_hard_body', 'Sound hard body', 'domain_condition', 'domain', apply=_make_body_apply(
                    'hard', lambda values: 0.0), validate=_validate_body, grids=_GRIDS,
                summary='A rigid body that scatters sound.',
                description=f'dp/dn = 0 on the outline. {_BODY_TEXT}'),
    FeatureType('sound_soft_body', 'Sound soft body', 'domain_condition', 'domain', params=_SOFT_PARAMS,
                apply=_make_body_apply('soft', lambda values: values['pressure'] * _phase(values)),
                validate=_validate_body, grids=_GRIDS,
                summary='A pressure-release body (a bubble), or one whose surface pressure is given.',
                description=f'p = p0 exp(j phase) on the outline (0 by default). {_BODY_TEXT}'),
    FeatureType('vibrating_body', 'Vibrating body', 'domain_condition', 'domain', params=_VIBRATING_PARAMS,
                apply=_make_body_apply('velocity', lambda values: values['normal_velocity'] * _phase(values)),
                validate=_validate_body, grids=_GRIDS,
                summary='A body whose surface moves in and out with a given velocity and radiates sound.',
                description='dp/dn = -j omega rho v_n, v_n out of the body (a pulsating cylinder of radius a: p = j rho '
                            f'c v_n H0^(2)(k r) / H1^(2)(k a)). {_BODY_TEXT}'),
    FeatureType('impedance_body', 'Impedance body', 'domain_condition', 'domain', params=_IMPEDANCE_PARAMS,
                apply=_make_body_apply('impedance', lambda values: values['impedance']), validate=_validate_body,
                grids=_GRIDS,
                summary='A body with a sound-absorbing surface given by its impedance.',
                description=f'dp/dn = j omega rho p / Z (Z = p / v into the body). {_BODY_TEXT}'),
    FeatureType('incident_plane_wave', 'Incident plane wave', 'source', None, params=_PLANE_WAVE_PARAMS,
                apply=_apply_plane_wave, grids=_GRIDS,
                summary='A plane sound wave arriving from far away, scattered by the bodies.',
                description='p_inc = A exp(j phase) exp(-j k d . x), d at angle from +x; probes and fields show the '
                            'total p and the scattered p_s.'),
    FeatureType('line_source', 'Line source', 'source', 'point', params=_LINE_SOURCE_PARAMS, object_kinds=('point',),
                max_entities=1, apply=_apply_line_source, validate=validate_points_inside, grids=_GRIDS,
                summary='A small pulsating source at a point (a line source along the depth).',
                description='p_inc = (omega rho Q / 4) H0^(2)(k r) exp(j phase); must lie in the fluid.'),
    FeatureType('frequency_probe', 'Pressure probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='xy', apply=_apply_probe, result=_probe_result, validate=validate_points_inside,
                grids=_GRIDS,
                summary='Records the complex sound pressure at a point at every frequency.',
                description='Series p_re, p_im, p_abs, p_phase (total) and p_s_* (scattered) [Pa] vs frequency [Hz], '
                            'evaluated from the boundary solution (exact representation, no mesh interpolation); 0 '
                            'inside a body.'),
)

PRESSURE_ACOUSTICS_BEM = PhysicsType(
    name=TYPE_NAME,
    label='Pressure Acoustics, boundary elements',
    default_instance_name=INSTANCE_NAME,
    family='',
    group='structural',
    summary='Sound radiated or scattered by bodies in an open, unbounded fluid, from their outlines only: no '
            'absorbing layer needed. Planar 2D.',
    description='2D exterior Helmholtz boundary elements (bem2d module header; exp(+j omega t), G = -j/4 H0^(2)(k r)): '
                'constant pressure and flux on straight panels along the body outlines, midpoint collocation, the '
                'Burton-Miller combination (alpha = -j / k) solved densely per frequency_response frequency on the '
                'run backend (numpy or cupy); incident plane waves and line sources; the field at probe points (the '
                'exact boundary representation) and at the fluid element centroids for display. The fluid is '
                'homogeneous (settings density, sound_speed) and unbounded: the window and its outer faces are no '
                'boundary, bodies must be closed inside it.',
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
    dimensions=(2,),
    backends=('gpu', 'cpu'),   # the dense assembly, solve and field on the Domain's xp (cupyx.scipy.special)
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    from .selftests_bem import BEM_SELFTEST_CASES
    return BEM_SELFTEST_CASES


def register(registry):
    """The pressure_acoustics_bem type, then its selftest loader."""
    registry.register_physics(PRESSURE_ACOUSTICS_BEM)
    registry.register_selftests(_selftest_cases)
