"""Model-layer definition of the 'ray_acoustics_3d' physics type (3D geometrical room acoustics by energy ray tracing on
a tetrahedron mesh: settings, obstacle / wall / open boundary / source / receiver / energy decay features, validation,
estimates) and its selftest loader; registered by physics/acoustics/definition.register."""
import math

from ...core import time_estimate as te
from ...core.constants import FREE_MESH_KINDS, TETRAHEDRON_MESH
from ...core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, INT64_BYTES, MemoryEstimate
from ...model.definition_helpers import validate_points_inside, face_conflicts
from ...model.schema import STATIONARY_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from .definition_rays import bounce_counts, ray_state_ops, scatters
from .ray_trace3d import CHUNK_VALUES, GRID_TARGET_PER_WALL
from .solver_rays import FIELD_INFOS, STATE_NAMES

TYPE_NAME = 'ray_acoustics_3d'   # = selftests_rays3d.TYPE_NAME (selftests never import this)
INSTANCE_NAME = 'ray_acoustics_3d'
_GRIDS = (TETRAHEDRON_MESH,)
# run-time recipe, priced per loop round of ray_trace3d.trace_3d: per ray and grid cell visited the candidate walls' plane
# tests (traverse_kernel: ~20 flops, most stop at the distance test; one 12-float64 wall_planes row) and the cell step
# (cells visited ~ the mean free path / cell size + 1); the rest is unfused array code, each operation with its own
# arrays (counted from the code: float64 values moved, launches): per ray and receiver _receive, per ray the state
# passes (decay, ledger, reflection, compaction) and those of a diffuse reflection
_WALL_FLOPS, _WALL_ARRAYS = 20.0, 12
_CELL_FLOPS = 20.0
_RECEIVER_FLOPS, _RECEIVER_ARRAYS, _RECEIVER_LAUNCHES = 35.0, 49, 50
_RAY_ARRAYS = 14             # float64 of the ray state held at once
_RAY_PASSES, _RAY_LAUNCHES = 200, 85
_DIFFUSE_PASSES, _DIFFUSE_LAUNCHES = 140, 45
_RAY_SYNCS = 12              # mask selections, nonzero and count_nonzero of one round (their sizes are read back)
_CHUNK_ARRAYS = 12           # float64 (plus as many bool) per (ray, receiver) value of a chunk at once
_CANDIDATES_PER_CELL = 12.0
_ENTRIES_PER_WALL = 4.0      # grid cells a wall is listed in (cell >= the median wall edge)
_FACE_AREA = math.sqrt(3.0) / 4.0

_SETTINGS = (
    Param('sound_speed', 'float', 343.0, label='Sound speed', unit='m/s', min=0.0, min_exclusive=True,
          help='Speed of sound c of the air (rays travel at c).', tip='Speed of sound.'),
    Param('air_attenuation', 'float', 0.0, label='Air attenuation', unit='1/m', min=0.0,
          help='Energy attenuation coefficient m of the air: a ray keeps exp(-m s) of its energy over a path s (m = '
               'alpha_dB / 4.343; ~0.001-0.01 1/m in the kHz range).',
          tip='Energy lost per metre of travel in the air.'),
    Param('wall_absorption', 'float', 0.1, label='Wall absorption', min=0.0, max=1.0,
          help='Energy absorption coefficient alpha of the window faces and of obstacles without their own (wall '
               'features override per boundary).', tip='Fraction of the energy a wall absorbs per hit.'),
    Param('wall_scattering', 'float', 0.0, label='Wall scattering', min=0.0, max=1.0,
          help='Scattering coefficient s: the probability that a reflection is diffuse (Lambert) instead of '
               'specular.', tip='Fraction of reflections that scatter diffusely.'),
    Param('duration', 'float', 0.5, label='Duration', unit='s', min=0.0, min_exclusive=True,
          help='Length of the traced impulse response: rays stop at this time.', tip='Length of the impulse response.'),
    Param('time_bin', 'float', 1e-3, label='Time bin', unit='s', min=0.0, min_exclusive=True,
          help='Width of the receiver histogram and room energy bins.', tip='Time resolution of the impulse response.'),
    Param('rays_per_source', 'int', 100000, label='Rays per source', min=1, max=100_000_000,
          help='Rays per source along a Fibonacci sphere (equal solid angles). Each receiver should be crossed by '
               'many direct rays: about rays x R^2 / (4 d^2) at distance d for radius R.',
          tip='Number of rays each source emits.'),
    Param('max_reflections', 'int', 200, label='Max reflections', min=0, max=100_000,
          help='Rays stop after this many wall hits (their energy is booked as dropped).',
          tip='Upper limit of reflections per ray.'),
    Param('energy_cutoff', 'float', 1e-6, label='Energy cutoff', min=0.0, max=0.5,
          help='Rays whose energy falls below this fraction of their start energy stop (booked as dropped).',
          tip='Relative energy at which a ray is abandoned.'),
    Param('seed', 'int', 1, label='Random seed', min=0, max=2 ** 31 - 1,
          help='Seed of the diffuse reflection draws (a cpu and a gpu run draw different streams).',
          tip='Seed for diffuse reflections.'),
    Param('surface_refinement', 'int', 0, label='Curved wall refinement', min=0, max=3,
          help='Each wall face is split into 4^level flat triangles on the curved (geometry_order 2) face: smoother '
               'curved walls at 4^level the wall count (flat faces gain nothing: keep 0).',
          tip='Makes curved walls smoother for the rays.'),
    Param('field_rays', 'int', 2000, label='Map rays per source', min=0, max=10_000_000,
          help='Rays per source that also sample the exposure map (0: no map); the map is a ray-density estimate on '
               'voxels, noisy where few of them pass.', tip='Rays used for the exposure map (0 = none).'),
    Param('field_cells', 'int', 60, label='Map cells', min=1, max=400,
          help='Voxels of the exposure map along the longest window side (cubic voxels: memory ~ 8 field_cells^3 '
               'bytes x the aspect ratios).', tip='Resolution of the exposure map.'),
)

_ABSORPTION_PARAM = Param('absorption', 'float', 0.1, label='Absorption', min=0.0, max=1.0,
                          help='Energy absorption coefficient alpha of this wall.', tip='Absorbed fraction per hit.')
_SCATTERING_PARAM = Param('scattering', 'float', 0.0, label='Scattering', min=0.0, max=1.0,
                          help='Probability of a diffuse (Lambert) reflection.', tip='Diffusely scattered fraction.')
_SOURCE_PARAMS = (Param('energy', 'float', 1.0, label='Energy', unit='J', min=0.0, min_exclusive=True,
                        help='Energy the impulse source emits at t = 0.', tip='Emitted energy.'),)
_RECEIVER_PARAMS = (Param('radius', 'float', 0.2, label='Radius', unit='m', min=0.0, min_exclusive=True,
                          help='Radius R of the counting sphere: larger catches more rays (less noise), smaller '
                               'resolves arrival times better (R / c).', tip='Radius of the receiver sphere.'),)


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
        faces = ctx.boundary_faces(selection.entities)
        if open_boundary:
            solver.add_wall(faces, 1.0, 0.0, open_boundary=True)
        else:
            solver.add_wall(faces, values['absorption'], values['scattering'])
        return None
    return apply


def _apply_source(ctx, solver, feature_spec, values, selection):
    solver.add_source(ctx.point_position(_single_point(feature_spec, selection)), values['energy'])
    return None


def _apply_receiver(ctx, solver, feature_spec, values, selection):
    return solver.add_receiver(ctx.point_position(_single_point(feature_spec, selection)), values['radius'],
                               label=f'Energy density at {feature_spec.name}')


def _receiver_result(session, solver, receiver, feature_spec, options):
    return receiver.result()


def _apply_decay(ctx, solver, feature_spec, values, selection):
    return solver.add_energy_decay(label=f'Room energy ({feature_spec.name})')


def _decay_result(session, solver, record, feature_spec, options):
    return record.result()


def _create(ctx, physics_spec, values):
    from .solver_rays3d import RayAcousticsPhysics3D   # lazy: solver code at create only
    names = ('sound_speed', 'air_attenuation', 'wall_absorption', 'wall_scattering', 'duration', 'time_bin',
             'rays_per_source', 'max_reflections', 'energy_cutoff', 'seed', 'surface_refinement', 'field_rays',
             'field_cells')
    return RayAcousticsPhysics3D(ctx.domain, **{name: values[name] for name in names})


# ---- validation (CPU only) ----
def _validate(vctx, physics_spec, settings_values):
    """A source; the time bin within the duration; something recording."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = [issue for types in (('wall', 'open_boundary'), ('obstacle',))   # a wall on an obstacle acts there
              for issue in face_conflicts(vctx, physics_spec, types, path, holds=lambda feature: True)]
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    if not any(feature.type == 'impulse_source' for feature in enabled):
        issues.append(Issue('error', path, 'no source: add an impulse_source at a point in the fluid'))
    if not any(feature.type in ('receiver', 'energy_decay') for feature in enabled) and not settings_values[
            'field_rays']:
        issues.append(Issue('warning', path, 'nothing records: add a receiver or an energy_decay, or set field_rays'))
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
    """(receivers, rays, wall triangles bound, path segments per ray guess, trace loop rounds guess, cells per segment
    guess, map samples bound, map voxels) of the model."""
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    sources = sum(1 for feature in features if feature.type == 'impulse_source')
    receivers = sum(1 for feature in features if feature.type == 'receiver')
    rays = float(max(sources, 1) * settings_values['rays_per_source'])
    from ...model.geometry import domain_size, domain_size_z
    sizes = [*domain_size(context.spec, context.parameters), domain_size_z(context.spec, context.parameters)]
    volume = sizes[0] * sizes[1] * sizes[2]
    area = 2.0 * (sizes[0] * sizes[1] + sizes[1] * sizes[2] + sizes[2] * sizes[0])
    spacing = float(getattr(mesh, 'dx_min', 0.0) or 0.0)
    obstacles = sum(1 for feature in features if feature.type == 'obstacle')
    # walls: the window faces at the element size plus an obstacle surface bounded by the window surface each
    walls = ((1 + obstacles) * 4.0 ** settings_values['surface_refinement'] * area / (_FACE_AREA * spacing * spacing)
             if spacing > 0.0 else 12.0)
    # reflections: a ray's mean is the path over the 3D mean free path 4 V / S of the window; the loop runs until the
    # last ray stops, the direction of most wall hits (path x |(1 / Lx, 1 / Ly, 1 / Lz)|, up to one more per axis)
    free_path = 4.0 * volume / area if area > 0.0 else 1.0
    path = settings_values['sound_speed'] * settings_values['duration']
    segments, rounds = bounce_counts(settings_values, path / max(free_path, 1e-30),
                                     path * math.hypot(*(1.0 / max(size, 1e-30) for size in sizes)) + 2.0)
    cell = max((volume / max(GRID_TARGET_PER_WALL * walls, 1.0)) ** (1.0 / 3.0), spacing) if volume > 0.0 else 1.0
    cells_per_segment = free_path / cell + 1.0
    map_rays = float(max(sources, 1) * min(settings_values['field_rays'], settings_values['rays_per_source']))
    voxel = max(sizes) / settings_values['field_cells'] if max(sizes) > 0.0 else 1.0
    samples = map_rays * path / (0.5 * voxel)
    voxels = (math.prod(max(1, math.ceil(size / voxel)) for size in sizes) if settings_values['field_rays'] and
              max(sizes) > 0.0 else 0)
    return receivers, rays, walls, segments, rounds, cells_per_segment, samples, voxels


def _memory_estimate(settings_values, mesh, context):
    """Per-element state; the walls and the acceleration grid's cell lists, the ray state, the chunk temporaries of the
    receiver tests, the histograms, room energy and the exposure voxels on the run backend (uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return MemoryEstimate()
    receivers, rays, walls, _, _, _, samples, voxels = _counts(settings_values, mesh, context)
    bins = math.ceil(settings_values['duration'] / settings_values['time_bin'])
    grid = int((GRID_TARGET_PER_WALL + _ENTRIES_PER_WALL) * walls * 4)   # int32 cell starts and wall lists
    return MemoryEstimate.from_items(
        ((f'element state ({len(STATE_NAMES)} x float32)', len(STATE_NAMES) * FLOAT32_BYTES * int(mesh.n_elements)),
         ('receiver histograms and room energy', FLOAT64_BYTES * (max(receivers, 1) + 1) * bins),
         ('exposure voxels', FLOAT64_BYTES * voxels),
         ('wall triangles and acceleration grid', int(walls * 16 * FLOAT64_BYTES) + grid)),
        transient_items=(('trace', 'ray state', int(_RAY_ARRAYS * FLOAT64_BYTES * rays)),
                         ('trace', 'receiver chunk temporaries',
                          int(_CHUNK_ARRAYS * (FLOAT64_BYTES + BOOL_BYTES) * min(CHUNK_VALUES, rays * receivers))),
                         ('trace', 'map samples', int(6 * (FLOAT64_BYTES + INT64_BYTES) * min(CHUNK_VALUES, samples)))))


def _time_estimate(settings_values, mesh, context):
    """One trace: per loop round the grid traversal (cells visited x candidate walls), receiver chords and state passes
    of the rays still travelling (path segments / rounds of them on average); the map samples (bounded by the
    duration) (uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return te.TimeEstimate(not_estimated=('ray_acoustics_3d on a rectangular-cell or triangle mesh',))
    receivers, rays, _, segments, rounds, cells, samples, _ = _counts(settings_values, mesh, context)
    seconds = ('solvers', context.name, 'counters', 'trace_seconds')
    travelling = rays * segments / rounds
    candidates = travelling * cells * _CANDIDATES_PER_CELL
    chords = travelling * receivers
    per_bounce = (te.Elementwise(_WALL_ARRAYS * FLOAT64_BYTES * candidates, 2 * FLOAT64_BYTES * travelling, numba=True,
                                 flops=_WALL_FLOPS * candidates + _CELL_FLOPS * travelling * cells, flop_bytes=8),
                  te.Elementwise(_RECEIVER_ARRAYS * FLOAT64_BYTES * chords, 0.0,
                                 launches=_RECEIVER_LAUNCHES * max(1, math.ceil(chords / CHUNK_VALUES)),
                                 flops=_RECEIVER_FLOPS * chords, flop_bytes=8),
                  ray_state_ops(travelling, (_RAY_PASSES, _RAY_LAUNCHES), (_DIFFUSE_PASSES, _DIFFUSE_LAUNCHES),
                                scatters(settings_values, context.physics_spec)), te.Sync(_RAY_SYNCS))
    items = [te.TimeItem('bounces of all rays (grid traversal, receiver chords, ray state)', 'bounce', rounds, 'guess',
                         per_bounce, limit=settings_values['max_reflections'] + 1.0,
                         counter=('solvers', context.name, 'counters', 'iterations'), seconds_counter=seconds)]
    if settings_values['field_rays']:
        items.append(te.TimeItem('exposure map samples', 'trace', 1.0, 'bounded',
                                 (te.Elementwise(8 * FLOAT64_BYTES * samples, FLOAT64_BYTES * samples,
                                                 launches=max(1, math.ceil(samples / CHUNK_VALUES)),
                                                 flops=40.0 * samples, flop_bytes=8),),
                                 seconds_counter=seconds))
    return te.TimeEstimate(tuple(items))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind == TETRAHEDRON_MESH:
        return ('Energy rays traced between the walls (the surfaces of the obstacles and the window faces); the mesh '
                'elements only carry the walls and show the exposure map. A coarse mesh is enough for flat walls.',
                [])
    if mesh_kind in FREE_MESH_KINDS:
        return 'Needs a tetrahedron mesh (3D).', ['triangle meshes are not supported (use ray_acoustics)']
    return 'Needs a tetrahedron mesh (3D).', ['rectangular-cell meshes are not supported']


_FEATURES = (
    FeatureType('obstacle', 'Obstacle', 'domain_condition', 'domain', params=(_ABSORPTION_PARAM, _SCATTERING_PARAM),
                apply=_apply_obstacle, validate=_validate_obstacle, grids=_GRIDS,
                summary='A solid region the rays reflect from (a pillar, furniture, a room outside the walls).',
                description='The selected domains are no air: rays reflect at their surface with this absorption and '
                            'scattering (wall features on the surface override them).'),
    FeatureType('wall', 'Wall', 'boundary_condition', 'boundary', params=(_ABSORPTION_PARAM, _SCATTERING_PARAM),
                apply=_make_wall_apply(False), grids=_GRIDS,
                summary='Sets the absorption and scattering of walls; inside the air a selected surface becomes a '
                        'thin wall reflecting on both sides.',
                description='Outer faces, obstacle surfaces, or object surfaces inside the air (thin two-sided walls); '
                            'two on one face or object are refused.'),
    FeatureType('open_boundary', 'Open boundary', 'boundary_condition', 'boundary', apply=_make_wall_apply(True),
                grids=_GRIDS,
                summary='An opening: rays that reach it leave the model (a window or door to the outside).',
                description='Absorption 1, booked as escaped energy in the ray_energy_balance.'),
    FeatureType('impulse_source', 'Impulse source', 'source', 'point', params=_SOURCE_PARAMS, object_kinds=('point',),
                max_entities=1, apply=_apply_source, validate=validate_points_inside, grids=_GRIDS,
                summary='An omnidirectional source emitting a short burst of sound energy at t = 0.',
                description='rays_per_source rays along a Fibonacci sphere, energy / rays each; must lie in the air.'),
    FeatureType('receiver', 'Receiver', 'probe', 'point', params=_RECEIVER_PARAMS, object_kinds=('point',),
                max_entities=1, result_kind='xy', apply=_apply_receiver, result=_receiver_result,
                validate=validate_points_inside, grids=_GRIDS,
                summary='Records the energy impulse response (energy density versus time) in a small sphere.',
                description='Series energy_density [J/m^3] (bin mean), exposure [J s/m^3] (time integral so far) and '
                            'schroeder_db (backward-integrated decay) vs time [s]; extras time_bin, radius, histogram '
                            '(time-integrated energy density per bin).'),
    FeatureType('energy_decay', 'Room energy decay', 'monitor', None, result_kind='xy', apply=_apply_decay,
                result=_decay_result, grids=_GRIDS,
                summary='The total sound energy left in the room versus time, with the Sabine and Eyring '
                        'reverberation times.',
                description='Series room_energy [J] (rays in flight at the bin centres), energy_density [J/m^3] (room '
                            'mean) and level_db (re the first bin) vs time [s]; extras volume, surface_area, '
                            'mean_absorption, air_attenuation, sound_speed, sabine_t60, eyring_t60 [s], time_bin '
                            '(solver_rays3d.EnergyDecayRecord).'),
)

RAY_ACOUSTICS_3D = PhysicsType(
    name=TYPE_NAME,
    label='Ray Acoustics (3D)',
    default_instance_name=INSTANCE_NAME,
    family='',
    group='structural',
    summary='Room acoustics by sound rays in 3D: echoes, reverberation and energy impulse responses of rooms much '
            'larger than the wavelength.',
    description='3D geometrical acoustics by energy ray tracing (ray_trace3d module header): impulse sources emit '
                'rays along a Fibonacci sphere, walls (obstacle surfaces, the window faces, thin walls; mesh faces, '
                'split on curved faces by surface_refinement) absorb and reflect them specularly or diffusely '
                '(Lambert, by a scattering coefficient), the air attenuates them; a uniform grid accelerates the '
                'ray-triangle tests; spherical receivers record the time-binned energy-density impulse response, '
                'energy_decay the room energy with Sabine / Eyring reverberation times, a subset of rays samples an '
                'exposure map on voxels. No phase: valid where the wavelength is small against the room and its '
                'features. One trace per stationary study on the run backend (numpy or cupy). Not here: frequency '
                'bands, source directivity, edge diffraction, image-source hybrids.',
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
    dimensions=(3,),
    backends=('gpu', 'cpu'),
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    from .selftests_rays3d import RAY3D_SELFTEST_CASES
    return RAY3D_SELFTEST_CASES


def register(registry):
    """The ray_acoustics_3d type, then its selftest loader."""
    registry.register_physics(RAY_ACOUSTICS_3D)
    registry.register_selftests(_selftest_cases)
