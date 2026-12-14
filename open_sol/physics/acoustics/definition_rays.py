"""Model-layer definition of the 'ray_acoustics' physics type (2D geometrical room acoustics by energy ray tracing on a
triangle mesh: settings, obstacle / wall / open boundary / source / receiver features, validation, estimates) and its
selftest loader; registered by physics/acoustics/definition.register."""
import math

from ...core import time_estimate as te
from ...core.constants import FREE_MESH_KINDS, TRIANGLE_MESH
from ...core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, INT64_BYTES, MemoryEstimate
from ...model.definition_helpers import numpy_calls, validate_points_inside
from ...model.schema import STATIONARY_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from .ray_trace import CHUNK_VALUES
from .solver_rays import FIELD_INFOS, STATE_NAMES

TYPE_NAME = 'ray_acoustics'   # = selftests_rays.TYPE_NAME (selftests never import this)
INSTANCE_NAME = 'ray_acoustics'
_GRIDS = (TRIANGLE_MESH,)
# run-time recipe (uncalibrated), priced per bounce of all rays (priced per ray, each would pay a launch latency): per
# ray and wall the intersection (~25 flops, ~6 float64 arrays of a chunk), per ray and receiver the chord (~30 flops),
# per ray the passes over its state (ledger, reflection, compaction)
_WALL_FLOPS, _WALL_ARRAYS = 25.0, 6
_RECEIVER_FLOPS, _RECEIVER_ARRAYS = 30.0, 8
_RAY_ARRAYS = 12    # float64 / int64 of the ray state held at once
_RAY_PASSES = 45    # float64 per ray and bounce read or written by the state passes
_CHUNK_ARRAYS = 8

_SETTINGS = (
    Param('sound_speed', 'float', 343.0, label='Sound speed', unit='m/s', min=0.0, min_exclusive=True,
          help='Speed of sound c of the air (rays travel at c).', tip='Speed of sound.'),
    Param('air_attenuation', 'float', 0.0, label='Air attenuation', unit='1/m', min=0.0,
          help='Energy attenuation coefficient m of the air: a ray keeps exp(-m s) of its energy over a path s (m = '
               'alpha_dB / 4.343; ~0.001-0.01 1/m in the kHz range).',
          tip='Energy lost per metre of travel in the air.'),
    Param('wall_absorption', 'float', 0.1, label='Wall absorption', min=0.0, max=1.0,
          help='Energy absorption coefficient alpha of the window edge and of obstacles without their own (wall '
               'features override per boundary).', tip='Fraction of the energy a wall absorbs per hit.'),
    Param('wall_scattering', 'float', 0.0, label='Wall scattering', min=0.0, max=1.0,
          help='Scattering coefficient s: the probability that a reflection is diffuse (Lambert) instead of '
               'specular.', tip='Fraction of reflections that scatter diffusely.'),
    Param('duration', 'float', 0.5, label='Duration', unit='s', min=0.0, min_exclusive=True,
          help='Length of the traced impulse response: rays stop at this time.', tip='Length of the impulse response.'),
    Param('time_bin', 'float', 1e-3, label='Time bin', unit='s', min=0.0, min_exclusive=True,
          help='Width of the receiver histogram bins.', tip='Time resolution of the impulse response.'),
    Param('rays_per_source', 'int', 20000, label='Rays per source', min=1, max=100_000_000,
          help='Rays per source at evenly spaced angles. Each receiver should be crossed by many direct rays: about '
               'rays x 2 R / (2 pi d) at distance d for radius R.', tip='Number of rays each source emits.'),
    Param('max_reflections', 'int', 200, label='Max reflections', min=0, max=100_000,
          help='Rays stop after this many wall hits (their energy is booked as dropped).',
          tip='Upper limit of reflections per ray.'),
    Param('energy_cutoff', 'float', 1e-6, label='Energy cutoff', min=0.0, max=0.5,
          help='Rays whose energy falls below this fraction of their start energy stop (booked as dropped).',
          tip='Relative energy at which a ray is abandoned.'),
    Param('seed', 'int', 1, label='Random seed', min=0, max=2 ** 31 - 1,
          help='Seed of the diffuse reflection draws (a cpu and a gpu run draw different streams).',
          tip='Seed for diffuse reflections.'),
    Param('curve_segments', 'int', 4, label='Segments per curved edge', min=1, max=64,
          help='Straight wall segments per curved mesh edge (P2 geometry); straight collinear edges merge into one '
               'segment.', tip='Resolution of curved walls.'),
    Param('field_rays', 'int', 2000, label='Map rays per source', min=0, max=10_000_000,
          help='Rays per source that also sample the exposure map (0: no map); the map is a ray-density estimate, '
               'noisy where few of them pass.', tip='Rays used for the exposure map (0 = none).'),
    Param('field_cells', 'int', 200, label='Map cells', min=1, max=4000,
          help='Cells of the exposure map along the longer window side.', tip='Resolution of the exposure map.'),
)

_ABSORPTION_PARAM = Param('absorption', 'float', 0.1, label='Absorption', min=0.0, max=1.0,
                          help='Energy absorption coefficient alpha of this wall.', tip='Absorbed fraction per hit.')
_SCATTERING_PARAM = Param('scattering', 'float', 0.0, label='Scattering', min=0.0, max=1.0,
                          help='Probability of a diffuse (Lambert) reflection.', tip='Diffusely scattered fraction.')
_SOURCE_PARAMS = (Param('energy', 'float', 1.0, label='Energy', unit='J/m', min=0.0, min_exclusive=True,
                        help='Energy per metre of depth the impulse source emits at t = 0.', tip='Emitted energy.'),)
_RECEIVER_PARAMS = (Param('radius', 'float', 0.1, label='Radius', unit='m', min=0.0, min_exclusive=True,
                          help='Radius R of the counting circle: larger catches more rays (less noise), smaller '
                               'resolves arrival times better (R / c).', tip='Radius of the receiver circle.'),)


def _single_point(feature_spec, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"feature '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return selection.objects[0]


def _apply_obstacle(ctx, solver, feature_spec, values, selection):
    from ...core.backend import to_host
    solver.add_obstacle(to_host(ctx.domain_mask(selection.entities)), values['absorption'], values['scattering'])
    return None


def _make_wall_apply(open_boundary):
    def apply(ctx, solver, feature_spec, values, selection):
        entities = list(selection.outer_faces) + list(selection.objects)
        edges = ctx.boundary_edges(entities)
        if open_boundary:
            solver.add_wall(edges, 1.0, 0.0, open_boundary=True)
        else:
            solver.add_wall(edges, values['absorption'], values['scattering'])
        return None
    return apply


def _apply_source(ctx, solver, feature_spec, values, selection):
    solver.add_source(ctx.point(_single_point(feature_spec, selection)), values['energy'])
    return None


def _apply_receiver(ctx, solver, feature_spec, values, selection):
    return solver.add_receiver(ctx.point(_single_point(feature_spec, selection)), values['radius'],
                               label=f'Energy density at {feature_spec.name}')


def _receiver_result(session, solver, receiver, feature_spec, options):
    return receiver.result()


def _create(ctx, physics_spec, values):
    from .solver_rays import RayAcousticsPhysics   # lazy: solver code at create only
    names = ('sound_speed', 'air_attenuation', 'wall_absorption', 'wall_scattering', 'duration', 'time_bin',
             'rays_per_source', 'max_reflections', 'energy_cutoff', 'seed', 'curve_segments', 'field_rays',
             'field_cells')
    return RayAcousticsPhysics(ctx.domain, **{name: values[name] for name in names})


# ---- validation (CPU only) ----
def _validate(vctx, physics_spec, settings_values):
    """A source; the time bin within the duration; receivers resolvable: R / c against the time bin (info)."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = []
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    if not any(feature.type == 'impulse_source' for feature in enabled):
        issues.append(Issue('error', path, 'no source: add an impulse_source at a point in the fluid'))
    if not any(feature.type == 'receiver' for feature in enabled):
        issues.append(Issue('warning', path, 'no receiver: only the exposure map is computed'))
    if settings_values['time_bin'] > settings_values['duration']:
        issues.append(Issue('error', path, f"time_bin {settings_values['time_bin']:g} s exceeds the duration "
                                           f"{settings_values['duration']:g} s"))
    return issues


def _validate_obstacle(vctx, physics_spec, feature_spec, values):
    if feature_spec.selection and 'all' in feature_spec.selection:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      "an obstacle cannot be 'all': the rays travel in the remaining fluid")]
    return []


# ---- estimates ----
def _counts(settings_values, mesh, context):
    """(sources, receivers, rays, wall segments bound, bounce guess, map samples bound) of the model."""
    from ...model.geometry import domain_size
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    sources = sum(1 for feature in features if feature.type == 'impulse_source')
    receivers = sum(1 for feature in features if feature.type == 'receiver')
    rays = float(max(sources, 1) * settings_values['rays_per_source'])
    size_x, size_y = domain_size(context.spec, context.parameters)
    spacing = float(getattr(mesh, 'dx_min', 0.0) or 0.0)
    perimeter = 2.0 * (size_x + size_y)
    # walls: the 4 merged window sides plus obstacle outlines at the element size (bounded by the window perimeter
    # per obstacle feature, curved chords included)
    obstacles = sum(1 for feature in features if feature.type == 'obstacle')
    walls = 4.0 + (obstacles * settings_values['curve_segments'] * perimeter / spacing if spacing > 0.0 else 0.0)
    # bounces: the duration over the 2D mean free path pi A / U of the window, capped by max_reflections and by the
    # energy cutoff at the wall absorption
    free_path = math.pi * size_x * size_y / perimeter if perimeter > 0.0 else 1.0
    bounces = settings_values['sound_speed'] * settings_values['duration'] / max(free_path, 1e-30)
    absorption = settings_values['wall_absorption']
    if 0.0 < absorption < 1.0 and settings_values['energy_cutoff'] > 0.0:
        bounces = min(bounces, math.log(settings_values['energy_cutoff']) / math.log(1.0 - absorption))
    bounces = max(1.0, min(bounces, float(settings_values['max_reflections']) + 1.0))
    map_rays = float(max(sources, 1) * min(settings_values['field_rays'], settings_values['rays_per_source']))
    cell = max(size_x, size_y) / settings_values['field_cells'] if max(size_x, size_y) > 0.0 else 1.0
    samples = map_rays * settings_values['sound_speed'] * settings_values['duration'] / (0.5 * cell)
    return sources, receivers, rays, walls, bounces, samples


def _memory_estimate(settings_values, mesh, context):
    """Per-element state; the ray state, the chunk temporaries of the wall / receiver tests, the histograms and the
    exposure grid on the run backend (uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return MemoryEstimate()
    _, receivers, rays, _, _, _ = _counts(settings_values, mesh, context)
    bins = math.ceil(settings_values['duration'] / settings_values['time_bin'])
    cells = settings_values['field_cells'] ** 2 if settings_values['field_rays'] else 0
    return MemoryEstimate.from_items(
        ((f'element state ({len(STATE_NAMES)} x float32)', len(STATE_NAMES) * FLOAT32_BYTES * int(mesh.n_elements)),
         ('receiver histograms', FLOAT64_BYTES * max(receivers, 1) * bins),
         ('exposure grid', FLOAT64_BYTES * cells)),
        transient_items=(('trace', 'ray state', int(_RAY_ARRAYS * FLOAT64_BYTES * rays)),
                         ('trace', 'wall / receiver chunk temporaries',
                          int(_CHUNK_ARRAYS * (FLOAT64_BYTES + BOOL_BYTES) * CHUNK_VALUES)),
                         ('trace', 'map samples', int(4 * (FLOAT64_BYTES + INT64_BYTES) * CHUNK_VALUES))))


def _time_estimate(settings_values, mesh, context):
    """One trace: per bounce of all rays the wall intersections, the receiver chords and the passes over the ray state;
    the map samples (bounded by the duration) (uncalibrated; the bounce count is a mean-free-path guess)."""
    if mesh.kind not in _GRIDS:
        return te.TimeEstimate(not_estimated=('ray_acoustics on a rectangular-cell or tetrahedron mesh',))
    _, receivers, rays, walls, bounces, samples = _counts(settings_values, mesh, context)
    seconds = ('solvers', context.name, 'counters', 'trace_seconds')
    tests, chords = rays * walls, rays * receivers
    per_bounce = (te.Elementwise(FLOAT64_BYTES * (_WALL_ARRAYS * tests + _RECEIVER_ARRAYS * chords), 0.0,
                                 launches=max(1, math.ceil(tests / CHUNK_VALUES)),
                                 flops=_WALL_FLOPS * tests + _RECEIVER_FLOPS * chords, flop_bytes=8),
                  te.Elementwise(_RAY_PASSES * FLOAT64_BYTES * rays, 0.0), numpy_calls(80))
    items = [te.TimeItem('bounces of all rays (wall intersections, receiver chords, ray state)', 'bounce', bounces,
                         'guess', per_bounce, limit=settings_values['max_reflections'] + 1.0,
                         counter=('solvers', context.name, 'counters', 'iterations'), seconds_counter=seconds)]
    if settings_values['field_rays']:
        items.append(te.TimeItem('exposure map samples', 'trace', 1.0, 'bounded',
                                 (te.Elementwise(6 * FLOAT64_BYTES * samples, FLOAT64_BYTES * samples,
                                                 launches=max(1, math.ceil(samples / CHUNK_VALUES)),
                                                 flops=30.0 * samples, flop_bytes=8),),
                                 seconds_counter=seconds))
    return te.TimeEstimate(tuple(items))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind == TRIANGLE_MESH:
        return ('Energy rays traced between the walls (the outlines of the obstacles and the window edge); the mesh '
                'elements only carry the walls and show the exposure map.', [])
    if mesh_kind in FREE_MESH_KINDS:
        return 'Needs a triangle mesh (2D).', ['tetrahedron meshes are not supported']
    return 'Needs a triangle mesh (2D).', ['rectangular-cell meshes are not supported']


_FEATURES = (
    FeatureType('obstacle', 'Obstacle', 'domain_condition', 'domain', params=(_ABSORPTION_PARAM, _SCATTERING_PARAM),
                apply=_apply_obstacle, validate=_validate_obstacle, grids=_GRIDS,
                summary='A solid region the rays reflect from (a pillar, furniture, a room outside the walls).',
                description='The selected domains are no air: rays reflect at their outline with this absorption and '
                            'scattering (wall features on the outline override them).'),
    FeatureType('wall', 'Wall', 'boundary_condition', 'boundary', params=(_ABSORPTION_PARAM, _SCATTERING_PARAM),
                apply=_make_wall_apply(False), grids=_GRIDS,
                summary='Sets the absorption and scattering of walls; inside the air a selected line or outline '
                        'becomes a thin wall reflecting on both sides.',
                description='Outer faces, obstacle outlines, or lines / domain outlines inside the air (thin two-sided '
                            'walls); later features win an edge.'),
    FeatureType('open_boundary', 'Open boundary', 'boundary_condition', 'boundary', apply=_make_wall_apply(True),
                grids=_GRIDS,
                summary='An opening: rays that reach it leave the model (a window or door to the outside).',
                description='Absorption 1, booked as escaped energy in the ray_energy_balance.'),
    FeatureType('impulse_source', 'Impulse source', 'source', 'point', params=_SOURCE_PARAMS, object_kinds=('point',),
                max_entities=1, apply=_apply_source, validate=validate_points_inside, grids=_GRIDS,
                summary='An omnidirectional source emitting a short burst of sound energy at t = 0.',
                description='rays_per_source rays at evenly spaced angles, energy / rays each; must lie in the air.'),
    FeatureType('receiver', 'Receiver', 'probe', 'point', params=_RECEIVER_PARAMS, object_kinds=('point',),
                max_entities=1, result_kind='xy', apply=_apply_receiver, result=_receiver_result,
                validate=validate_points_inside, grids=_GRIDS,
                summary='Records the energy impulse response (energy density versus time) in a small circle.',
                description='Series energy_density [J/m^3] (bin mean), exposure [J s/m^3] (time integral so far) and '
                            'schroeder_db (backward-integrated decay) vs time [s]; extras time_bin, radius, histogram '
                            '(time-integrated energy density per bin).'),
)

RAY_ACOUSTICS = PhysicsType(
    name=TYPE_NAME,
    label='Ray Acoustics',
    default_instance_name=INSTANCE_NAME,
    family='',
    group='structural',
    summary='Room acoustics by sound rays: echoes, reverberation and energy impulse responses of rooms much larger '
            'than the wavelength. Planar 2D.',
    description='2D geometrical acoustics by energy ray tracing (ray_trace module header): impulse sources emit rays at '
                'evenly spaced angles, walls (obstacle outlines, the window edge, thin walls) absorb and reflect them '
                'specularly or diffusely (Lambert, by a scattering coefficient), the air attenuates them; circular '
                'receivers record the time-binned energy-density impulse response, a subset of rays samples an '
                'exposure map. No phase: valid where the wavelength is small against the room and its features. One '
                'trace per stationary study on the run backend (numpy or cupy).',
    settings=_SETTINGS,
    features=_FEATURES,
    state_fields=tuple(FIELD_INFOS[name] for name in STATE_NAMES),
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY,),
    default_study={'type': STATIONARY_STUDY, 'settings': {}},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    dimensions=(2,),
    backends=('gpu', 'cpu'),
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    from .selftests_rays import RAY_SELFTEST_CASES
    return RAY_SELFTEST_CASES


def register(registry):
    """The ray_acoustics type, then its selftest loader."""
    registry.register_physics(RAY_ACOUSTICS)
    registry.register_selftests(_selftest_cases)
