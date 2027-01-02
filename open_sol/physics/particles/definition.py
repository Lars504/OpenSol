"""Model-layer definition of the 'charged_particle_tracing' physics type (relativistic charged particles in the static
E and B of other physics on the same triangle / tetrahedron mesh: settings, release / wall / obstacle features,
validation, estimates) and its selftest loader; registered by register()."""
import math

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import (ATOMIC_MASS_UNIT, ELECTRON_MASS, ELEMENTARY_CHARGE, FREE_MESH_KINDS, PROTON_MASS,
                               TETRAHEDRON_MESH, TRIANGLE_MESH)
from ...core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, INT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, axisymmetric_issues, azimuthal_order_of,
                                         face_conflicts, geometry_param, is_axisymmetric, validate_points_inside)
from ...model.definition_infinite import INFINITE_ELEMENTS_FEATURE
from ...model.definition_periodic import PERIODIC_FEATURE
from ...model.schema import (STATIONARY_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path, refusal_issue,
                             resolve_values)
from .solver import (EMITTER_WITHOUT_FEEDBACK, FIELD_INFOS, PLACEMENTS, SPACE_CHARGE_COUPLING, STATE_NAMES,
                     TYPE_NAME)
from .tracer import DWELL_CHUNK, INTERACTIONS, METHODS

INSTANCE_NAME = 'particles'
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
# source types by name (registered by packages after this one in name order: literals, not imported)
ELECTROSTATICS_TYPE_NAME = 'electrostatics'
CURRENTS_TYPE_NAME = 'electric_currents'
MAGNETOSTATICS_TYPE_NAME = 'magnetostatics'
MAGNETOSTATICS_3D_TYPE_NAME = 'magnetostatics_3d'
ELECTRIC_SOURCE_TYPES = (ELECTROSTATICS_TYPE_NAME, CURRENTS_TYPE_NAME)
DYNAMIC_SOURCE_TYPES = ('electric_currents_ac', 'electric_currents_transient', 'magnetic_fields_ac',
                        'magnetic_fields_ac_3d', 'magnetic_fields_transient', 'magnetic_fields_transient_3d')
SPECIES = ('electron', 'proton', 'ion', 'custom')
_ION = (('species', ('ion',)),)
_CUSTOM = (('species', ('custom',)),)
_VECTOR = (('direction', ('vector',)),)
# run-time recipe per round of the integrator loop over the running particles (tracer._boris / _adaptive, counted from
# the code): host bytes per particle of a locate (a triangle / tetrahedron PointLocator) plus a field sample, the push
# and state passes, and the numpy calls of one round; adaptive rounds locate and sample six stage points
_POINT_BYTES = {TRIANGLE_MESH: 4000.0, TETRAHEDRON_MESH: 6000.0}
_PUSH_BYTES = {'boris': 1500.0, 'adaptive': 6000.0}
_ROUND_CALLS = {'boris': 80, 'adaptive': 300}
_LOCATES = {'boris': 1, 'adaptive': 6}
_ROUNDS_PER_CROSSING = 8.0   # automatic step guess: rounds per smallest-element size of window crossed (4 / transit)
# memory: float64 values per particle held by the trace records (start / end state, energies, status) and by the
# integrator state of a running particle (x, u, the new x / u, E, B, location; adaptive: seven stages of (x, u))
_RECORD_VALUES = 24
_STATE_VALUES = {'boris': 30, 'adaptive': 70}
_HIT_BYTES = 6 * FLOAT64_BYTES + BOOL_BYTES   # particle, wall, time, plane point (<= 3), energy, reflected
# magnetostatics_3d source: its flux_sampler corner table, once per source solve (host bytes per element of the
# geometry, the P2 / Nedelec-1 contractions at the four corners and the table; counted from the code) and its calls
_CORNER_TABLE_BYTES = 1000.0
_CORNER_TABLE_CALLS = 40      # per element chunk
EMITTER_FEATURE = 'space_charge_limited_emitter'
_RELEASE_FEATURES = ('point_release', 'boundary_release', EMITTER_FEATURE)
# exact deposit (feedback or emitter): the face walk of residence.ElementWalk, float64 values per element and vertex
# (gradient d + 1 by d, neighbour, origin), and host bytes per particle and round (a move leaves its element every
# 1 / TRANSIT_FRACTION rounds; einsum passes over (d + 1, d) blocks); calls of the walk per round
_WALK_BYTES = 1000.0
_WALK_CALLS = 60
_FEEDBACK_ITERATIONS = 20    # guess: traces of a space-charge loop at relaxation 0.3 to 0.5
_CORNER_CHUNK = 20_000        # = magnetic solver_fem3d.POST_CHUNK (a literal: no import of a later package)


def species_charge_mass(values) -> tuple:
    """(charge [C], mass [kg]) of resolved settings: electron, proton, ion (charge_state Z, atomic mass A [u]: q = Z e,
    m = A u - Z m_e) or custom."""
    species = values['species']
    if species == 'electron':
        return -ELEMENTARY_CHARGE, ELECTRON_MASS
    if species == 'proton':
        return ELEMENTARY_CHARGE, PROTON_MASS
    if species == 'ion':
        state = int(values['charge_state'])
        return state * ELEMENTARY_CHARGE, float(values['mass_number']) * ATOMIC_MASS_UNIT - state * ELECTRON_MASS
    return float(values['charge']), float(values['mass'])


_SETTINGS = (
    Param('electric_field_physics', 'ref', None, label='Electric field from physics', ref_kind='physics',
          optional=True,
          help='Name of the electrostatics or electric_currents physics whose static E = -grad V pushes the particles '
               '(same mesh, solved by the same stationary study; the finite-element gradient of V, so P2 gives a '
               'field linear inside each element). None: no electric field. At least one of the two field physics is '
               'needed. Time-harmonic and transient types are refused.',
          tip='The electric field physics that accelerates the particles; leave empty when there is none.'),
    Param('magnetic_field_physics', 'ref', None, label='Magnetic field from physics', ref_kind='physics',
          optional=True,
          help='Name of the magnetostatics (2D triangles: B = curl A of the finite-element A) or magnetostatics_3d '
               '(tetrahedra: the finite-element B = mu (mu0 T - grad u) + B_r at the particle, linear inside each '
               'element with quadratic elements or a coil, constant with linear elements and no coil) physics whose '
               'static B bends the particles (same mesh, solved by the same stationary study). None: no magnetic '
               'field.',
          tip='The magnetic field physics that bends the particle paths; leave empty when there is none.'),
    geometry_param(
        'the field is uniform along z; particles move in 3D (z is free: E x B drift and gyration about an in-plane B '
        'leave the drawing plane) and meet walls by their (x, y); currents and space charge per metre of depth',
        'the field is symmetric about the axis; particles move in 3D (the azimuth is free, angular momentum carried), '
        'walls by their (r, z); a release point stands for one particle at azimuth 0, currents and space charge are '
        'whole rings',
        'particles move in 3D but the walls and fields are those of the drawing extended along the depth.',
        'Particles move in 3D around the axis.', axis_text='particles pass through the axis; a wall there does nothing'),
    Param('species', 'choice', 'electron', choices=SPECIES, label='Particle species',
          choice_labels=(('electron', 'Electrons'), ('proton', 'Protons'), ('ion', 'Ions'),
                         ('custom', 'Custom charge and mass')),
          help="electron (q = -e, m = m_e), proton (q = e, m = m_p), ion (q = charge_state e, m = mass_number u - "
               "charge_state m_e) or custom (charge, mass). One species per physics.",
          tip='Which particles are traced.'),
    Param('charge_state', 'int', 1, min=-200, max=200, label='Ion charge state', visible_if=_ION,
          help='Z of an ion (q = Z e; negative for negative ions; 0 = neutral: straight paths).',
          tip='How many elementary charges the ion carries.'),
    Param('mass_number', 'float', 1.008, min=0.0, min_exclusive=True, label='Atomic mass', unit='u', visible_if=_ION,
          help='Mass of the neutral atom / molecule in unified atomic mass units (argon 39.948); the ion mass is '
               'this minus charge_state electron masses.',
          tip='Mass of the atom in atomic mass units, for example 39.948 for argon.'),
    Param('charge', 'float', -ELEMENTARY_CHARGE, label='Particle charge', unit='C', visible_if=_CUSTOM,
          help='Charge q of a custom particle (any sign; 0: straight paths).', tip='Charge of one particle.'),
    Param('mass', 'float', ELECTRON_MASS, min=0.0, min_exclusive=True, label='Particle mass', unit='kg',
          visible_if=_CUSTOM, help='Rest mass m of a custom particle.', tip='Mass of one particle.'),
    Param('integrator', 'choice', 'boris', choices=METHODS, label='Integrator',
          choice_labels=(('boris', 'Boris (fixed step)'), ('adaptive', 'Adaptive step')),
          help="'boris': relativistic Boris leapfrog at the fixed time_step (energy exact in a pure B, E x B drift "
               "exact, gyro-phase error (omega dt)^3 / 12 per step); 'adaptive': Dormand-Prince 5(4) with a step per "
               'particle to the tolerance, at most a quarter of its element (the smallest height) per step so that no '
               'wall or element is jumped (energy drifts with the tolerance in a pure B).',
          tip='How the equations of motion are stepped; the fixed-step method conserves energy in magnetic fields.'),
    Param('time_step', 'float', 0.0, min=0.0, label='Time step', unit='s',
          help='Step of the Boris push (adaptive: the first step); 0 = automatic: the least of max_time, 1 / '
               'steps_per_gyration of the shortest gyration period 2 pi m / (|q| B_max) and a quarter of a small '
               'element (10th percentile of the free element sizes) over the top speed (start energy plus |q| times '
               'the electric potential span). A Boris step longer than a thin wall can jump it.',
          tip='Time per step; zero chooses it from the fields, the mesh and the particle speed.'),
    Param('steps_per_gyration', 'int', 32, min=4, max=1_000_000, label='Steps per gyration',
          help='Automatic time step: steps per gyration period at the largest |B| (Boris radius error ~ (2 pi / '
               'steps)^2 / 8, phase error (2 pi / steps)^2 / 12 per turn).',
          tip='How finely the automatic step resolves the circling in a magnetic field.'),
    Param('tolerance', 'float', 1e-6, min=0.0, max=0.1, min_exclusive=True, label='Tolerance',
          visible_if=(('integrator', ('adaptive',)),),
          help='Adaptive error per step: position relative to the window diagonal, momentum relative to |u| + the '
               'top momentum.', tip='Accuracy of the adaptive integrator; smaller is more exact and slower.'),
    Param('max_time', 'float', 1e-6, min=0.0, min_exclusive=True, label='Maximum time', unit='s',
          help='Particles still flying at this time end there (status flying).',
          tip='How long each particle is followed at most.'),
    Param('max_steps', 'int', 100_000, min=1, max=10 ** 9, label='Maximum steps',
          help='Integrator rounds per trace at most (Boris: steps; adaptive: accepted steps and wall contacts per '
               'particle, about 5 or more per element crossed); particles still flying end with status max_steps and a '
               'warning gives their number.', tip='Upper limit of steps per particle.'),
    Param('wall_interaction', 'choice', 'stop', choices=INTERACTIONS, label='Wall interaction',
          choice_labels=(('stop', 'Absorb (stop)'), ('specular', 'Reflect like a mirror'),
                         ('diffuse', 'Reflect diffusely')),
          help='What the window edge and every boundary no particle_wall / particle_obstacle claims does: stop '
               '(absorbed), specular (mirrored about the wall normal, same energy) or diffuse (same energy, cosine-law '
               'direction into the free region, seeded). Infinite-element layers of the sources count as walls.',
          tip='What happens to particles at the outer edge and other unassigned walls.'),
    Param('trajectory_points', 'int', 500, min=2, max=1_000_000, label='Points per trajectory',
          help='Recorded points per particle path at most (plus its end point): a full path keeps every second point '
               'and records half as often, so long paths stay evenly covered.',
          tip='How many points of each path are kept for display.'),
    Param('seed', 'int', 1, min=0, max=2 ** 31 - 1, label='Random seed',
          help='Seed of the release positions / directions and diffuse reflections (cpu and gpu runs agree: the '
               'trace runs on the host).', tip='Seed of the random draws.'),
)

_INTERACTION_PARAM = Param('interaction', 'choice', 'stop', choices=INTERACTIONS, label='Interaction',
                           choice_labels=(('stop', 'Absorb (stop)'), ('specular', 'Reflect like a mirror'),
                                          ('diffuse', 'Reflect diffusely')),
                           help='stop (absorbed: counted in the hit current), specular (mirrored, same energy) or '
                                'diffuse (same energy, cosine-law direction, seeded).',
                           tip='What happens to particles that reach it.')


def _release_params(boundary):
    directions = ('normal', 'lambert', 'vector', 'isotropic') if boundary else ('vector', 'isotropic')
    labels = (('normal', 'Along the surface normal'), ('lambert', 'Cosine law about the normal'),
              ('vector', 'Along a direction'), ('isotropic', 'All directions'))
    return (
        Param('count', 'int', 100 if boundary else 1, min=1, max=100_000_000,
              label='Particles' if boundary else 'Particles per point',
              help=('Particles on the selected boundary by area (axisymmetric: ring area); see placement.'
                    if boundary else 'Particles released at each selected point.'),
              tip='How many particles start here.'),
        Param('energy', 'float', 0.0, min=0.0, label='Kinetic energy', unit='eV',
              help='Start kinetic energy (relativistic: (gamma - 1) m c^2) of every particle; 0 = at rest.',
              tip='Energy of the particles at the start, in electronvolts.'),
        Param('direction', 'choice', directions[0], choices=directions, label='Direction',
              choice_labels=tuple(entry for entry in labels if entry[0] in directions),
              help=("'normal': within spread of the normal into the free region; 'lambert': cosine law about it; "
                    if boundary else '')
                   + "'vector': within spread of (dir_x, dir_y, dir_z) (planar: z out of the drawing; axisymmetric: "
                     "(r, z, phi) components at the release, phi the azimuthal one; 3D: x, y, z); 'isotropic': "
                     'uniform over all directions (planar: out of the drawing too).'
                   + (' normal / lambert need faces with free space on one side only.' if boundary else ''),
              tip='Which way the particles start.'),
        *(Param(f'dir_{axis}', 'float', 1.0 if axis == 'x' else 0.0, label=f'Direction {axis}', visible_if=_VECTOR,
                help=f'{axis} component of the release direction (normalised; see direction).',
                tip=f'Component {axis} of the start direction.') for axis in 'xyz'),
        Param('spread', 'float', 0.0, min=0.0, max=180.0, label='Spread half-angle', unit='deg',
              visible_if=(('direction', ('vector', 'normal') if boundary else ('vector',)),),
              help='Half-angle of the cone the directions fill uniformly by solid angle (0: all along the axis).',
              tip='How far the start directions scatter about the chosen direction.'),
        Param('current', 'float', 0.0, min=0.0, label='Current', unit='A', space_units=(('planar', 'A/m'),),
              help='Charge flow the release stands for, shared equally by its particles (sign: the charge): weights '
                   'the hit currents of walls and the space_charge field; 0 = counts only.',
              tip='The beam current these particles represent; zero just counts particles.'),
        *((Param('placement', 'choice', 'random', choices=PLACEMENTS, label='Start points',
                 choice_labels=(('random', 'Random over the boundary'), ('even', 'Evenly spaced')),
                 help="'random': drawn by area, seeded; 'even': each particle in the middle of an equal share of the "
                      'area, in the order of the mesh faces (3D: a low-discrepancy sequence within them): a smooth '
                      'space charge from few particles.',
                 tip='How the start points are spread; even spacing gives a smoother beam with few particles.'),)
          if boundary else ()),
    )


POINT_RELEASE_PARAMS = _release_params(False)
BOUNDARY_RELEASE_PARAMS = _release_params(True)
EMITTER_PARAMS = (
    Param('rays_per_face', 'int', 4, min=1, max=10_000, label='Paths per mesh face',
          help='Particle paths from each selected mesh edge (2D: evenly spaced) or face (3D: rounded up to a square '
               'number of equal triangles); each carries the current of its share of the area.',
          tip='How many particle paths start from each mesh face of the emitter; more paths give a smoother beam.'),
    Param('virtual_distance', 'float', 0.0, min=0.0, label='Virtual distance', unit='m',
          help='Depth d of the virtual diode: the potential is sampled and the paths start at this distance from the '
               'surface along its normal. 0 = automatic: 3 x the median depth of the elements on the emitter. Small '
               'against the curvature radius of the emitter and the distance to the next electrode, but at least about '
               'two elements (the build refuses a mesh correction of half the voltage or more).',
          tip='Thickness of the thin layer in front of the emitter that is solved by formula; zero takes three mesh '
              'elements.'),
    Param('max_current_density', 'float', 0.0, min=0.0, label='Largest current density', unit='A/m^2',
          help='What the surface can supply (thermionic or extraction limit): the emission is the smaller of this and '
               'the space-charge limit; 0 = no such limit.',
          tip='The most current per area the surface can give off; zero means only the space charge limits it.'),
)


def _vector(values):
    return tuple(float(values[f'dir_{axis}']) for axis in 'xyz')


def _faces(ctx, solver, selection):
    entities = list(selection.outer_faces) + list(selection.objects)
    return ctx.boundary_edges(entities) if solver.dimensions == 2 else ctx.boundary_faces(entities)


def _apply_point_release(ctx, solver, feature_spec, values, selection):
    from .solver import ParticleRelease
    places = [ctx.point_position(name) if solver.dimensions == 3 else ctx.point(name) for name in selection.objects]
    return solver.add_release(ParticleRelease(feature_spec.name, 'points', places, values['count'], values['energy'],
                                              values['direction'], _vector(values), math.radians(values['spread']),
                                              values['current']))


def _apply_boundary_release(ctx, solver, feature_spec, values, selection):
    from .solver import ParticleRelease
    return solver.add_release(ParticleRelease(feature_spec.name, 'boundary', _faces(ctx, solver, selection),
                                              values['count'], values['energy'], values['direction'], _vector(values),
                                              math.radians(values['spread']), values['current'],
                                              values['placement']))


def _apply_emitter(ctx, solver, feature_spec, values, selection):
    from .emission import SpaceChargeEmitter
    return solver.add_release(SpaceChargeEmitter(feature_spec.name, _faces(ctx, solver, selection),
                                                 values['rays_per_face'], values['virtual_distance'],
                                                 values['max_current_density']))


def _apply_wall(ctx, solver, feature_spec, values, selection):
    return solver.add_wall(_faces(ctx, solver, selection), values['interaction'], feature_spec.name)


def _apply_obstacle(ctx, solver, feature_spec, values, selection):
    return solver.add_obstacle(to_host(ctx.domain_mask(selection.entities)), values['interaction'], feature_spec.name)


def _runtime_result(session, solver, runtime, feature_spec, options):
    return runtime.result(solver)


def _create(ctx, physics_spec, values):
    from .solver import ChargedParticlePhysics   # lazy: solver code at create only
    charge, mass = species_charge_mass(values)
    names = ('integrator', 'time_step', 'steps_per_gyration', 'tolerance', 'max_time', 'max_steps', 'wall_interaction',
             'trajectory_points', 'seed')
    electric, magnetic = values['electric_field_physics'], values['magnetic_field_physics']
    solver = ChargedParticlePhysics(ctx.domain, charge=charge, mass=mass, electric_physics=electric,
                                    magnetic_physics=magnetic,
                                    axisymmetric=is_axisymmetric(values) and not ctx.spec.is_3d,
                                    **{name: values[name] for name in names})
    solver.bind_sources(ctx.sim.physics)   # a live view: the sources are looked up at the trace (after their solve)
    for name in (electric, magnetic):   # their infinite-element layers are no free space
        if name:
            for feature in ctx.spec.physics_by_name(name).features:
                if feature.enabled and feature.type == INFINITE_ELEMENTS_FEATURE:
                    solver.add_blocked(to_host(ctx.domain_mask(feature.selection)))
    return solver


# ---- validation (CPU only) ----
def _source_issues(vctx, physics_spec, settings_values, path, setting, allowed):
    name = settings_values.get(setting)
    if not name:
        return []
    source = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    if source is None:   # reported by the generic ref check
        return []
    if source.name == physics_spec.name:
        return [Issue('error', path, f'{setting} names this physics itself')]
    if source.type in DYNAMIC_SOURCE_TYPES:
        return [Issue('error', path, f"{setting} '{name}' is a {source.type} physics (time-harmonic or transient): "
                                     f"particle tracing reads static fields only; use {' / '.join(allowed)}")]
    if source.type not in allowed:
        return [Issue('error', path, f"{setting} '{name}' is a {source.type} physics; it must be "
                                     f"{' or '.join(allowed)}")]
    issues = []
    if not vctx.spec.study.solves(name):
        issues.append(Issue('error', path, f"{setting} '{name}' is not solved by the study (solved_physics leaves it "
                                           'out): add it'))
    try:
        same_mesh = vctx.spec.mesh_of(source).name == vctx.spec.mesh_of(physics_spec).name
    except KeyError:   # an unknown mesh: reported at the physics
        same_mesh = True
    if not same_mesh:
        issues.append(Issue('error', path, f"{setting} '{name}' runs on another mesh: particles read its field per "
                                           'element, so both must use the same mesh'))
    source_values = vctx.values(vctx.registry.physics_type(source.type).settings, source.settings)
    if source_values and not vctx.spec.is_3d and \
            is_axisymmetric(source_values) != is_axisymmetric(settings_values):
        issues.append(Issue('error', path, f"{setting} '{name}' uses geometry "
                                           f"'{source_values.get('geometry')}', this physics "
                                           f"'{settings_values.get('geometry')}': set the same"))
    if azimuthal_order_of(source_values):
        issues.append(Issue('error', path, f"{setting} '{name}' solves azimuthal_order != 0: its field is no static "
                                           'axisymmetric field'))
    if any(feature.enabled and feature.type == PERIODIC_FEATURE for feature in source.features):
        issues.append(Issue('warning', path, f"{setting} '{name}' has periodic conditions: particles do not wrap "
                                             'around periodic sides (they meet them as walls)'))
    return issues


def _validate(vctx, physics_spec, settings_values):
    """Sources (static types on this mesh, solved, same geometry), at least one release, species mass, no mirror
    planes (overridable), 3D planar."""
    path = ('physics', physics_spec.name)
    if not settings_values:
        return []
    issues = [issue for types in (('particle_wall',), ('particle_obstacle',))   # a wall on an obstacle acts there
              for issue in face_conflicts(vctx, physics_spec, types, path, holds=lambda feature: True)]
    if not (settings_values.get('electric_field_physics') or settings_values.get('magnetic_field_physics')):
        issues.append(Issue('error', path, 'no field: set electric_field_physics and / or magnetic_field_physics'))
    three_d = vctx.spec.is_3d
    issues.extend(_source_issues(vctx, physics_spec, settings_values, path, 'electric_field_physics',
                                 ELECTRIC_SOURCE_TYPES))
    issues.extend(_source_issues(vctx, physics_spec, settings_values, path, 'magnetic_field_physics',
                                 (MAGNETOSTATICS_3D_TYPE_NAME,) if three_d else (MAGNETOSTATICS_TYPE_NAME,)))
    if three_d and is_axisymmetric(settings_values):
        issues.append(Issue('error', path, "geometry 'axisymmetric' needs a 2D model (this model is 3D: size_z is "
                                           "set); use geometry 'planar'"))
    elif is_axisymmetric(settings_values):
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, 'charged particle tracing'))
    if mirror_faces(vctx.spec):
        issues.append(refusal_issue(
            vctx.spec, path, 'the model has symmetry / mirror planes: particles cross them and are not mirrored; model '
                             'the whole geometry',
            "a mirror plane is a window wall for the particles: they stop there (wall_interaction 'stop') or, with "
            "'specular', turn back as the partner from the other half would arrive (right where the field is even "
            'about the plane, not where it changes sign); released and collected currents and counts are those of the '
            'modelled half only'))
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    if not any(feature.type in _RELEASE_FEATURES for feature in enabled):
        issues.append(Issue('error', path, f"no release: add a {', '.join(_RELEASE_FEATURES[:-1])} or "
                                           f'{EMITTER_FEATURE}'))
    electric = settings_values.get('electric_field_physics')
    for coupling in vctx.spec.couplings:
        if (coupling.enabled and coupling.type == 'field_transfer' and coupling.source == physics_spec.name
                and coupling.target == electric):
            issues.append(Issue('error', ('coupling', coupling.name),
                                f"'{coupling.name}' returns a field of the particles to the physics that moves them, "
                                f'but a field_transfer is applied once, without iterating; use '
                                f'{SPACE_CHARGE_COUPLING}'))
    charge, mass = species_charge_mass(settings_values)
    if not mass > 0.0:
        issues.append(Issue('error', path, f'the particle mass is {mass:g} kg: it must be > 0 (an ion of atomic mass '
                                           'below its charge_state electron masses?)'))
    if charge == 0.0:
        issues.append(Issue('info', path, 'the particles carry no charge: they fly in straight lines'))
    if any(feature.type == EMITTER_FEATURE for feature in enabled):
        if charge == 0.0:
            issues.append(Issue('error', path, f'a {EMITTER_FEATURE} needs charged particles'))
        if not electric:
            issues.append(Issue('error', path, f'a {EMITTER_FEATURE} needs an electric_field_physics (electrostatics)'))
        elif not space_charge_feedback(vctx.spec, physics_spec.name):
            issues.append(refusal_issue(
                vctx.spec, path, f'a {EMITTER_FEATURE} needs the coupling {SPACE_CHARGE_COUPLING} from '
                                 f"'{physics_spec.name}' to '{electric}'", EMITTER_WITHOUT_FEEDBACK))
    return issues


def space_charge_feedback(spec, physics_name) -> bool:
    """An enabled coupling returns the space charge of this particle physics to its field."""
    return any(coupling.enabled and coupling.type == SPACE_CHARGE_COUPLING and coupling.source == physics_name
               for coupling in spec.couplings)


def _validate_obstacle(vctx, physics_spec, feature_spec, values):
    if feature_spec.selection and 'all' in feature_spec.selection:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      "an obstacle cannot be 'all': the particles fly in the remaining space")]
    return []


def _validate_release(vctx, physics_spec, feature_spec, values):
    issues = []
    if values.get('direction') == 'vector' and not any(values.get(f'dir_{axis}') for axis in 'xyz'):
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            "direction 'vector' needs a non-zero (dir_x, dir_y, dir_z)"))
    return issues


def _validate_point_release(vctx, physics_spec, feature_spec, values):
    return _validate_release(vctx, physics_spec, feature_spec, values) + \
        validate_points_inside(vctx, physics_spec, feature_spec, values)


# ---- estimates ----
def particle_count(physics_spec, parameters, mesh) -> int:
    """Particles of the enabled releases (a point release: count x its selected entries; an emitter: a guess of one side
    of the window per selected entry; unresolved values skipped)."""
    total = 0
    for feature in physics_spec.features:
        if not feature.enabled or feature.type not in _RELEASE_FEATURES:
            continue
        params = {'point_release': POINT_RELEASE_PARAMS, 'boundary_release': BOUNDARY_RELEASE_PARAMS,
                  EMITTER_FEATURE: EMITTER_PARAMS}[feature.type]
        try:
            values = resolve_values(params, feature.params, parameters)
        except ValueError:   # reported by validation
            continue
        if feature.type == EMITTER_FEATURE:
            dims = _dimensions(mesh)
            faces = math.ceil((mesh.n_elements / (2.0 if dims == 2 else 6.0)) ** ((dims - 1) / dims)) * (dims - 1)
            total += faces * int(values['rays_per_face']) * max(len(feature.selection), 1)
            continue
        total += int(values['count']) * (max(len(feature.selection), 1) if feature.type == 'point_release' else 1)
    return total


def _exact_deposit(context) -> bool:
    """The run splits dwell times at the element faces (ChargedParticlePhysics.exact_residence)."""
    return space_charge_feedback(context.spec, context.physics_spec.name) or any(
        feature.enabled and feature.type == EMITTER_FEATURE for feature in context.physics_spec.features)


def _dimensions(mesh) -> int:
    return 3 if mesh.kind == TETRAHEDRON_MESH else 2


def _memory_estimate(settings_values, mesh, context):
    """Display fields per element on the run backend; on the host the per-element tables (free mask, walls, volumes,
    dwell sums), the particle records and decimated trajectories, the integrator state of the running particles, the
    buffered dwell entries, one hit per particle and, with a magnetostatics_3d source, the B table that source keeps
    for the particles (flux_sampler: B at the four corners of each element, counted whatever its order and coils);
    uncalibrated."""
    if mesh.kind not in _GRIDS:
        return MemoryEstimate()
    dims = _dimensions(mesh)
    count = particle_count(context.physics_spec, context.parameters, mesh)
    elements = int(mesh.n_elements)
    faces = (dims + 1) * elements // 2   # mesh edges / faces: each interior one shared by two elements
    points = int(settings_values['trajectory_points']) + 2
    integrator = settings_values['integrator']
    source_table = (('magnetic source B at the element corners (12 x float64 per element)',
                     12 * FLOAT64_BYTES * elements),) if dims == 3 and settings_values['magnetic_field_physics'] else ()
    walk = ((('element walk of the exact deposit', elements * FLOAT64_BYTES * ((dims + 1) ** 2 + dims)),)
            if _exact_deposit(context) else ())
    return MemoryEstimate.from_items(
        ((f'display fields ({len(STATE_NAMES)} x float32 per element)', len(STATE_NAMES) * FLOAT32_BYTES * elements),),
        host_items=(('element tables (free, wall, volume, dwell time / charge)',
                     elements * (BOOL_BYTES + INT64_BYTES + 3 * FLOAT64_BYTES) + faces * INT64_BYTES),
                    ('particle records', count * _RECORD_VALUES * FLOAT64_BYTES),
                    ('trajectories', count * (points * dims * FLOAT64_BYTES + 3 * INT64_BYTES)),
                    ('integrator state', count * _STATE_VALUES[integrator] * FLOAT64_BYTES),
                    ('dwell entries', min(DWELL_CHUNK, max(count, 1) * 64) * 3 * FLOAT64_BYTES),
                    ('wall hits', count * (_HIT_BYTES + (dims - 1) * FLOAT64_BYTES)), *source_table, *walk))


def rounds_guess(settings_values, mesh) -> tuple:
    """(integrator rounds, 'bounded' / 'guess') of one trace: max_time / time_step (Boris at a set step), else a guess
    of _ROUNDS_PER_CROSSING rounds per small element along the window (the automatic step's transit limit)."""
    max_steps = int(settings_values['max_steps'])
    if settings_values['time_step'] > 0.0 and settings_values['integrator'] == 'boris':
        return min(max_steps, math.ceil(settings_values['max_time'] / settings_values['time_step'])), 'bounded'
    across = max(float(mesh.n_elements), 1.0) ** (1.0 / _dimensions(mesh))
    return min(max_steps, math.ceil(_ROUNDS_PER_CROSSING * across)), 'guess'


def _time_estimate(settings_values, mesh, context):
    """One trace, with the space-charge feedback one per iteration of the study's loop (a guess): per integrator
    round the locate + field sample of every particle (six stage points adaptive), the push
    and state passes, the round's numpy calls; all particles counted running; with a magnetostatics_3d source the B
    corner table that source builds once for the trace (uncalibrated)."""
    if mesh.kind not in _GRIDS:
        return te.TimeEstimate(not_estimated=('charged_particle_tracing on a rectangular-cell mesh',))
    count = particle_count(context.physics_spec, context.parameters, mesh)
    integrator = settings_values['integrator']
    rounds, kind = rounds_guess(settings_values, mesh)
    per_round = (count * (_LOCATES[integrator] * _POINT_BYTES[mesh.kind] + _PUSH_BYTES[integrator]))
    calls = _ROUND_CALLS[integrator]
    if _exact_deposit(context):
        per_round, calls = per_round + count * _WALK_BYTES, calls + _WALK_CALLS
    traces, limit = 1, 1
    if space_charge_feedback(context.spec, context.physics_spec.name):
        limit = context.count('fixed_point_limit', te.FIXED_POINT_ITERATIONS_GUESS)
        traces, kind = min(_FEEDBACK_ITERATIONS, limit), 'guess'
    ops = (te.PythonCalls(calls), te.HostStream(per_round))
    counters = ('solvers', context.name, 'counters')
    items = [te.TimeItem('particle push rounds (locate, sample, push, walls)', 'round', rounds * traces, kind, ops,
                         limit=float(settings_values['max_steps']) * limit, counter=(*counters, 'iterations'),
                         seconds_counter=(*counters, 'trace_seconds'))]
    if mesh.kind == TETRAHEDRON_MESH and settings_values['magnetic_field_physics']:
        chunks = max(1, math.ceil(mesh.n_elements / _CORNER_CHUNK))
        items.append(te.TimeItem('magnetic source B corner table', 'table', 1, 'bounded',
                                 (te.PythonCalls(_CORNER_TABLE_CALLS * chunks),
                                  te.HostStream(_CORNER_TABLE_BYTES * float(mesh.n_elements)))))
    return te.TimeEstimate(tuple(items))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind in FREE_MESH_KINDS:
        return ('Particles are pushed through the fields of the other physics on this mesh; the mesh elements locate '
                'them, and the edge of the free space (window, obstacles) is their wall.', [])
    return 'Needs a triangle or tetrahedron mesh.', ['rectangular-cell meshes are not supported']


_SCALARS = ('released', 'absorbed_fraction', 'flying_fraction', 'invalid_fraction', 'mean_end_energy',
            'max_energy_error', 'time_step', 'emitted_current', 'returned_current', 'beam_charge')
_WALL_SCALARS = ('count', 'fraction', 'current', 'mean_energy')
_EMITTER_SCALARS = ('current', 'current_density')


def _scalar_outputs(settings_values, physics_spec):
    names = list(_SCALARS)
    for feature in physics_spec.features:
        if feature.enabled and feature.type in ('particle_wall', 'particle_obstacle'):
            names.extend(f'{feature.name}_{key}' for key in _WALL_SCALARS)
        elif feature.enabled and feature.type == EMITTER_FEATURE:
            names.extend(f'{feature.name}_{key}' for key in _EMITTER_SCALARS)
    return tuple(names)


_SCALARS_HELP = (
    'released [1] (particles traced), absorbed_fraction / flying_fraction (still flying at max_time or max_steps) / '
    'invalid_fraction (started outside the free region) [1], mean_end_energy [eV] (kinetic, over the traced '
    'particles), max_energy_error [eV] (largest |kinetic + q V change| of a particle: 0 in exact static fields; the '
    'integration and field error), time_step [s] (the step used), emitted_current [A] (planar A/m; all '
    'releases, sign of the charge), returned_current [A] (absorbed on the boundary it was released from), beam_charge '
    '[C] (planar C/m; the charge in flight: current x flight time). Per enabled particle_wall / particle_obstacle: '
    '<feature>_count [1] (particles it absorbed), <feature>_fraction [1] (of all released: the transmission to a '
    'collector), <feature>_current [A] (planar A/m; sign of the charge) and <feature>_mean_energy [eV] (of the '
    'absorbed ones at impact). Per enabled space_charge_limited_emitter: <feature>_current [A] (planar A/m) and '
    '<feature>_current_density [A/m^2] (mean over the emitting faces), sign of the charge. Example '
    '{"name": "T", "expression": "particles_collector_fraction"}.')

_RELEASE_RESULT = ("Result 'table', one row per particle: start (plane), end (planar x, y, z; axisymmetric r, z, phi; "
                   '3d x, y, z), end_time [s], start / end kinetic energy and energy_error [eV], steps, status '
                   '(flying, stopped, max_steps, invalid_start, step_underflow, not_emitted), wall (the feature that '
                   "stopped it, 'window' for the default walls); extras points (m, d) / line_start (n + 1,) of the "
                   'decimated trajectories, released, absorbed_fraction, mean_end_energy.')
_WALL_RESULT = ("Result 'table', one row per contact (absorbed or reflected): particle, release, time [s], plane point, "
                'kinetic energy [eV], reflected; extras count, fraction, current, mean_energy (also scalars).')

_FEATURES = (
    FeatureType('point_release', 'Point release', 'source', 'point', params=POINT_RELEASE_PARAMS,
                object_kinds=('point',), result_kind='table', apply=_apply_point_release, result=_runtime_result,
                validate=_validate_point_release, grids=_GRIDS,
                summary='Starts particles at points, with an energy and a direction.',
                description='count particles at each selected point (in the free region), energy, direction rule and '
                            'spread as set. ' + _RELEASE_RESULT),
    FeatureType('boundary_release', 'Boundary release', 'source', 'boundary', params=BOUNDARY_RELEASE_PARAMS,
                result_kind='table', apply=_apply_boundary_release, result=_runtime_result,
                validate=_validate_release, grids=_GRIDS,
                summary='Starts particles spread over a boundary, for example an emitting cathode surface.',
                description='count particles on the selected edges (2D) / faces (3D) that bound the free region, by '
                            'area (axisymmetric: ring area), uniformly within a face on its curved (P2) geometry, '
                            'drawn at random or evenly spaced (placement), moved 1e-9 x the window diagonal '
                            'into the free region. ' + _RELEASE_RESULT),
    FeatureType(EMITTER_FEATURE, 'Space-charge-limited emitter', 'source', 'boundary', params=EMITTER_PARAMS,
                result_kind='table', apply=_apply_emitter, result=_runtime_result, grids=_GRIDS,
                summary='An emitting surface, such as a hot cathode or an ion source opening, that gives off as much '
                        'current as the charge of the beam in front of it allows. Needs the coupling that returns the '
                        'beam space charge to the electric field.',
                description='Child-Langmuir emission over a virtual planar diode of depth d (virtual_distance) in '
                            'front of each path: J = (4 eps0 / 9) sqrt(2 |q| / m) U^(3/2) / d^2, U the voltage '
                            'across d in the solved field (corrected for the element-wise constant charge), at most '
                            'max_current_density; no emission where the field pushes the particles back (status '
                            'not_emitted). The paths start at the depth d along the surface normal with the energy '
                            'q U; the charge within d follows from the exact planar solution. Particles leave the '
                            'surface at rest (no thermal velocities), a magnetic field is ignored within d, the law '
                            'is nonrelativistic (warned from q U = 0.1 m c^2) and vacuum (eps0) is assumed. Needs '
                            f'the coupling {SPACE_CHARGE_COUPLING}. ' + _RELEASE_RESULT + ' Times and start energies '
                            'count from the depth d; more columns current and gap_voltage and extras current, '
                            'current_density, virtual_distance, mesh_correction, limited_fraction (share of the '
                            'current at max_current_density).'),
    FeatureType('particle_wall', 'Particle wall', 'boundary_condition', 'boundary', params=(_INTERACTION_PARAM,),
                result_kind='table', apply=_apply_wall, result=_runtime_result, grids=_GRIDS,
                summary='Sets what particles do at a boundary (absorbed or reflected) and counts the particles and '
                        'current reaching it.',
                description='Acts where the selected edges / faces bound the free region (window edge, obstacle '
                            'outlines); faces between two free elements are crossed freely (no thin walls). Two on '
                            'one face or object are refused. ' + _WALL_RESULT),
    FeatureType('particle_obstacle', 'Particle obstacle', 'domain_condition', 'domain', params=(_INTERACTION_PARAM,),
                result_kind='table', apply=_apply_obstacle, result=_runtime_result, validate=_validate_obstacle,
                grids=_GRIDS,
                summary='A solid region (an electrode, a grid) particles cannot enter: they are absorbed or reflected '
                        'at its surface.',
                description='The selected domains are no free space; particles meet their outline with this '
                            'interaction (particle_wall features on the outline win). ' + _WALL_RESULT),
)

CHARGED_PARTICLE_TRACING = PhysicsType(
    name=TYPE_NAME,
    label='Charged Particle Tracing',
    default_instance_name=INSTANCE_NAME,
    group='electrical',
    summary='Electron and ion paths in the electric and magnetic fields of other physics: beams, focusing, '
            'collection and transmission. 2D (planar, axisymmetric) and 3D.',
    description='Relativistic charged particles (du/dt = (q / m) (E + v x B), u = gamma v) pushed through the static E '
                'of an electrostatics / electric_currents physics and the B of a magnetostatics (triangles) / '
                'magnetostatics_3d (tetrahedra) physics on the same mesh (tracer module header): the Boris leapfrog '
                'at a fixed step or adaptive Dormand-Prince 5(4), all particles at once on the host. Releases at '
                'points or from boundaries (energy, direction, spread, current), walls where particles leave the free '
                'elements (window edge, obstacles, infinite-element layers of the sources: stop / specular / diffuse), '
                'crossings found by bisection. One trace per changed source field (in the stationary study once the '
                'sources are solved, else on read). Outputs: per-release particle tables with the trajectories, hit '
                'tables and scalars per wall, the dwell_time and space_charge fields per element. The fields '
                'see the particles only with the coupling particles_electrostatics_space_charge (steady beams: field '
                'and trace repeated until they agree; emission by a fixed release current or a '
                'space_charge_limited_emitter; no transient particle-in-cell model, no magnetic field of the beam). '
                'Planar models move particles in 3D in a field '
                'uniform along z; axisymmetric ones in a field symmetric about the axis.',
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
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=_SCALARS_HELP,
    dimensions=(2, 3),
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    backends=('gpu', 'cpu'),
    grids=_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    from .selftests import PARTICLE_SELFTEST_CASES
    return PARTICLE_SELFTEST_CASES


def register(registry):
    """The charged_particle_tracing type, then its selftest loader."""
    registry.register_physics(CHARGED_PARTICLE_TRACING)
    registry.register_selftests(_selftest_cases)
