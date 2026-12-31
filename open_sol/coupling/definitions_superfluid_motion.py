"""Coupling type solid_superfluid_motion: the vibrations of a solid and the waves of its superfluid helium film (and of the
helium in filled holes) as joint modes of an eigenfrequency, optomechanics or quantum_noise study, or driven together in
a frequency_response study, or moving together step by step in a time_dependent study; discovered and registered by
definitions.register.

No slot carries it: the study solves the solid first and hands its modes to the film (schema.CouplingType.joint_modes,
solver_hooks.JointModeSolver); the terms are in physics/superfluid/wall_motion.py. A driven response is solved by the
film for both, whichever comes first (physics/superfluid/driven_wall.py, hook harmonic_coupling of the solid). A film
seen from above lies on a face of a solid drawn as its section beside it (physics/superfluid/face_motion.py); only
there a run in time knows the solid (physics/superfluid/wall_in_time.py: the film steps its vibration modes)."""
from ..core.constants import AZIMUTHAL_ORDER_SETTING, TENSOR_MESH
from ..model.definition_helpers import coupled_optical_name, is_axisymmetric, mesh_kind_of, selected_material_data
from ..model.definition_quantum import QUANTUM_FEATURES, TEMPERATURE_PHYSICS_PARAM
from ..model.geometry import bounding_box, expand_entities
from ..model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, OPTOMECHANICAL_STUDIES,
                            TIME_DEPENDENT_STUDY, CouplingType, Issue, Param)
from .index_terms import physics_and_type

MOTION_COUPLING = 'solid_superfluid_motion'
SOLID, SOLID_3D = 'solid_mechanics', 'solid_mechanics_3d'     # = the names in physics.mechanics.definition* (not imported)
AXISYMMETRIC_FILM, SURFACE_FILM = 'superfluid_film_axisymmetric', 'superfluid_film_3d'   # = superfluid.definition_common's
FLAT_FILM = 'superfluid_film'                                                 # seen from above, on a face of the solid
_FILMS_OF = {SOLID: (AXISYMMETRIC_FILM, FLAT_FILM), SOLID_3D: (SURFACE_FILM,)}
JOINT_STUDIES = (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, *OPTOMECHANICAL_STUDIES)
LIGHT_FEATURE, BATH_FEATURE, DAMPING_FEATURE = 'optomechanical_coupling', 'mechanical_bath', 'linear_damping'
HEATING_FEATURE = 'light_heating'                                             # of a film, and of a solid
FILM_TEMPERATURE_FEATURE = 'film_temperature'
# steady flows (superfluid/wall_flow.py)
FLOW_FEATURES = ('vortex', 'persistent_current', 'spread_vortices', 'vortex_cluster', 'earlier_vortices')
# damping a solid computes from its solved modes, beside its eigen solve: joint modes do not contain it
OUTSIDE_DAMPING = ('thermoelastic_damping', 'squeeze_film_damping', 'slide_film_damping')
# features of a film that describe it at rest, its helium or its results, and those whose terms know a moving wall (linear.py,
# thermal.py, optomechanics.py, wall_flow.py); every other one takes the wall as at rest or gives a wave that does not
# know the solid
STILL_FEATURES = ('film', 'uncoated_solid', 'filled_volume', 'hole_table', 'static_load', 'resonance_table', 'film_table',
                  'film_probe', 'film_profile', 'film_surface', 'mode_shapes', DAMPING_FEATURE,
                  FILM_TEMPERATURE_FEATURE, 'evaporation', 'substrate_conductance', 'loss_table', LIGHT_FEATURE,
                  'optical_deformation', BATH_FEATURE, 'corner_helium', 'corner_table', *FLOW_FEATURES,
                  'vortex_splitting', 'vortex_table', 'flow_table', 'response_tensor', HEATING_FEATURE, 'pin_site',
                  'surface_pinning', 'pin_table')
# of a film seen from above, in an eigenfrequency study: read from its joint modes (vortex_signal.py, swing.py)
_FLAT_STILL_FEATURES = ('vortex_motion', 'vortex_count', 'swing', 'swing_table')
# of these, what a driven response (superfluid/driven_wall.py) does not know, and why; the drives that it knows
_NOT_DRIVEN = {
    'filled_volume': 'the push of the helium in full holes', 'corner_helium': 'the push of the helium in corners',
    **dict.fromkeys((LIGHT_FEATURE, 'optical_deformation', BATH_FEATURE, HEATING_FEATURE), 'light and heat baths')}
DRIVEN_FEATURES = ('pressure_drive',)
# the same of a run in time (superfluid/wall_in_time.py)
TYPED_LIGHT, LIGHT_DRIVE = 'typed_optical_resonance', 'light_drive'
_NOT_IN_TIME = {
    'filled_volume': 'the push of the helium in full holes', 'corner_helium': 'the push of the helium in corners',
    'held_edge': 'a reservoir at the edge', 'optical_deformation': 'light at rest', BATH_FEATURE: 'a heat bath'}
IN_TIME_FEATURES = ('pressure_signal', 'heat_signal', 'initial_thickness', 'initial_mode', 'thickness_history',
                    'energy_history', 'vortex_motion', 'solid_motion', 'swing', 'swing_table', LIGHT_DRIVE, TYPED_LIGHT)
_ELASTIC = ('youngs_modulus', 'c11')                                          # a material with one is part of the solid
FACE_PARAMS = (
    Param('face_height', 'float', None, label='Height of the coated face', unit='m', optional=True,
          help='Only with superfluid_film: z (the y of the drawing) of the flat upper face of the solid that carries '
               'the film. Empty: the only upper face that reaches under the whole film.',
          tip='For a film drawn from above: the height of the face it lies on, in the section of the solid.\n\nEmpty: '
              'found by itself when there is only one.'),
    Param('axis_x', 'float', None, label='Axis of the solid, x', unit='m', optional=True,
          help='Only with superfluid_film: where the axis of the solid (the left side of its section) passes through '
               'the film seen from above, x in the drawing; with axis_y. Empty: the centre of the film, which must be '
               'round then.',
          tip='For a film drawn from above: x of the point on the axis of the solid.\n\nEmpty: the centre of the '
              'round film.'),
    Param('axis_y', 'float', None, label='Axis of the solid, y', unit='m', optional=True,
          help='As axis_x, y in the drawing.',
          tip='For a film drawn from above: y of the point on the axis of the solid.\n\nEmpty: the centre of the '
              'round film.'),
    Param('shift_per_displacement', 'float', None, label='Shift of the light by the vibration', unit='Hz/m',
          optional=True,
          help='Beside a typed_optical_resonance: in a time_dependent study with a light_drive, which needs it, in an '
               'eigenfrequency study for g0 of the joint modes (light_coupling). Shift of the optical resonance per '
               'metre of a_x of solid_motion, the displacement of each vibration at its largest place, x partner only '
               '(light on the +x side of the axis does not see the y partner). The light also pushes the solid by it. '
               '0: the vibration does not shift the light, as for an even ring of light on a body that swings '
               'sideways or tilts.',
          tip='For light given by its numbers: by how many hertz the resonance of the light moves when the '
              'solid moves by one metre.\n\nType 0 for light that runs evenly around the axis over a body that swings '
              'sideways.'))


class JointModes:
    """The runner's entry of the coupling: moves nothing itself; create tells the film which solid carries it."""
    joint_modes = True             # study: read by the eigen solve of the target, not by a transfer
    after_source_step = False

    def __init__(self, name, source, target, every):
        self.name, self.source, self.target, self.every = name, source, target, every
        self.source_fields = frozenset({(source, 'u_abs')})

    def apply(self, physics_by_name) -> None:
        raise RuntimeError(f"coupling '{self.name}': only the {', '.join(JOINT_STUDIES)} studies couple the vibrations of a "
                           'solid to its film')

    apply_now = flush = apply


class MovedByFilm(JointModes):
    """In a run in time the film steps both (hook transient_coupling of the solid): nothing to transfer."""
    joint_modes = False

    def apply(self, physics_by_name) -> None:
        pass

    apply_now = flush = apply


def _create_motion(ctx, coupling_spec, values, every):
    place = {}
    if next(spec.type for spec in ctx.spec.physics if spec.name == coupling_spec.target) == FLAT_FILM:
        axis = values['axis_x'], values['axis_y']
        place = {'face_height': values['face_height'], 'axis': None if None in axis else axis,
                 'shift_per_displacement': values['shift_per_displacement']}
    ctx.sim.physics[coupling_spec.target].follow_solid(coupling_spec.source, ctx.sim.physics, **place)
    kind = MovedByFilm if ctx.study_type == TIME_DEPENDENT_STUDY else JointModes
    return kind(coupling_spec.name, coupling_spec.source, coupling_spec.target, every)


# ---- validation (CPU only) ----
def _solid_issues(path, solid_spec, settings) -> list:
    """Errors for solids whose modes are not real standing vibrations of one closed body."""
    refused = {'axial_wavenumber': 'solves guided waves along an axis (axial_wavenumber)',
               'piezoelectric': 'is piezoelectric: the charges that go with its vibrations are not in the coupled system'}
    refused.update({f'periodic_{axis}': f'has periodic sides (periodic_{axis})' for axis in 'xyz'})
    refused.update({name: f'has absorbing layers ({name})' for name in settings if name.startswith('pml_')
                    and isinstance(settings[name], bool)})
    return [Issue('error', path, f"'{solid_spec.name}' {text}: such vibrations cannot be joined to the film")
            for name, text in refused.items() if settings.get(name) not in (None, False)]


def _enabled(spec, kind) -> list:
    return [feature for feature in spec.features if feature.enabled and feature.type == kind]


def _light(feature) -> tuple:
    """(optical physics, mode, normalisation, scattering) of an optomechanical_coupling."""
    params = feature.params if isinstance(feature.params, dict) else {}
    return (coupled_optical_name(feature), *(params.get(name, default) for name, default in (
        ('optical_mode', 1), ('optical_normalisation', 'automatic'), ('scattering', 'forward'))))


def _light_issues(vctx, path, solid_spec, film_spec) -> list:
    """A joint mode moves the light by film and solid together: each coupling of the film needs its partner on the solid.
    Quantum numbers count the joint modes only."""
    issues = []
    solid_side = _enabled(solid_spec, LIGHT_FEATURE)
    film_side = _enabled(film_spec, LIGHT_FEATURE)
    if vctx.study_type in OPTOMECHANICAL_STUDIES and not (solid_side and film_side):
        issues.append(Issue('error', path, f"an {vctx.study_type} study needs an {LIGHT_FEATURE} on both "
                                           f"'{solid_spec.name}' and '{film_spec.name}', to the same optical mode: a joint mode "
                                           'moves the light by both'))
        return issues
    known = [_light(feature) for feature in solid_side]
    for feature in film_side:
        if vctx.study_type in OPTOMECHANICAL_STUDIES and _light(feature) not in known:
            issues.append(Issue('error', path, f"'{feature.name}' of '{film_spec.name}' has no partner in '{solid_spec.name}': "
                                               f'add an {LIGHT_FEATURE} with the same optical_physics, optical_mode, '
                                               f"optical_normalisation and scattering ({_light(feature)[3]}) there"))
        elif vctx.study_type in OPTOMECHANICAL_STUDIES and known.count(_light(feature)) > 1:
            twins = ', '.join(f"'{own.name}'" for own in solid_side if _light(own) == _light(feature))
            issues.append(Issue('error', path, f"'{feature.name}' of '{film_spec.name}' has several partners in "
                                               f"'{solid_spec.name}' ({twins}): which one is the solid's part of g0 is "
                                               'open. Keep one enabled'))
    counted = [feature for feature in solid_spec.features if feature.enabled and feature.type in QUANTUM_FEATURES]
    if counted and vctx.study_type in OPTOMECHANICAL_STUDIES:
        issues.append(Issue('error', path, ', '.join(f"'{feature.name}' ({feature.type})" for feature in counted)
                            + f" of '{solid_spec.name}' counts vibrations that are part of the joint modes of "
                            f"'{film_spec.name}' (they would count twice): use the features of the film"))
    for feature in _enabled(film_spec, BATH_FEATURE):
        if (feature.params or {}).get(TEMPERATURE_PHYSICS_PARAM):
            issues.append(Issue('error', path, f"'{feature.name}' of '{film_spec.name}': {TEMPERATURE_PHYSICS_PARAM} weighs the "
                                               'temperature by the energy of the film alone; give a bath_temperature'))
    return issues


def _no_light_issues(vctx, path, film_spec) -> list:
    """What needs the light, or the heat, of film and solid in one drawing."""
    if vctx.study_type in OPTOMECHANICAL_STUDIES:
        return [Issue('error', path, f'the {vctx.study_type} study needs the light of one drawing on film and solid, '
                                     f"but '{film_spec.name}' is seen from above and its solid as a section: use "
                                     f'{AXISYMMETRIC_FILM} on the section, or an {EIGENFREQUENCY_STUDY} study, whose '
                                     f'result light_coupling has g0 under a {TYPED_LIGHT}')]
    kinds = (LIGHT_FEATURE,) * (vctx.study_type != EIGENFREQUENCY_STUDY)        # typed light: its result light_coupling
    refused = [feature for kind in (*kinds, BATH_FEATURE, HEATING_FEATURE)
               for feature in _enabled(film_spec, kind)]
    refused += [feature for feature in _enabled(film_spec, 'substrate_conductance')
                if (feature.params or {}).get('heat_physics')]
    return [Issue('error', path, f"'{feature.name}' ({feature.type}) of '{film_spec.name}' knows the film from above, "
                                 'not the light and the heat in the section of its vibrating solid: remove it, or use '
                                 f'{AXISYMMETRIC_FILM} on the section') for feature in refused]


def _flow_issues(path, film_spec) -> list:
    """What a flow over a vibrating wall does not go with (helium in holes: refused with any flow)."""
    flows = [feature for kind in FLOW_FEATURES for feature in _enabled(film_spec, kind)]
    if not flows:
        return []
    named = f"'{flows[0].name}' ({flows[0].type}) of '{film_spec.name}'"
    issues = []
    corners = _enabled(film_spec, 'corner_helium')
    if corners:
        issues.append(Issue('error', path, f"{named} and '{corners[0].name}' (corner_helium): the flow along corners "
                                           'that vibrate is not known. Disable one of the two, or the coupling'))
    light = _enabled(film_spec, HEATING_FEATURE)
    if light:
        issues.append(Issue('error', path, f"{named} and '{light[0].name}' ({HEATING_FEATURE}): how heat of light "
                                           'pushes a film that flows over a vibrating solid is not known. Disable one '
                                           'of the two, or the coupling (film_temperature works with a flow)'))
    return issues


def _driven_issues(path, film_spec, film) -> list:
    """What the driven response of film and solid does not know."""
    reasons = {feature.name: _NOT_DRIVEN[feature.type] for feature in film_spec.features
               if feature.enabled and feature.type in _NOT_DRIVEN}
    if film.get('hole_filling') == 'automatic':
        reasons['hole_filling automatic'] = _NOT_DRIVEN['filled_volume']
    reasons.update({feature.name: 'push of a solid that warms by a heat_physics; its conductivity, density and '
                                  'specific_heat work' for feature in _enabled(film_spec, 'substrate_conductance')
                    if (feature.params or {}).get('heat_physics')})
    if not reasons:
        return []
    return [Issue('error', path, f"in a {FREQUENCY_RESPONSE_STUDY} study "
                                 + ', '.join(f"'{name}' ({text})" for name, text in reasons.items())
                                 + f" of '{film_spec.name}' is not known on a vibrating solid: remove it, or use the "
                                 f'{EIGENFREQUENCY_STUDY} study')]


def _in_time_issues(vctx, path, solid_spec, film_spec, solid, film, values) -> list:
    """What a run in time of film and solid does not know (superfluid/wall_in_time.WallInTime refuses the rest)."""
    if film_spec.type != FLAT_FILM:
        return [Issue('error', path, (
            f'a {TIME_DEPENDENT_STUDY} study moves a solid with its film only under a film seen from above '
            f"({FLAT_FILM}); that of '{film_spec.name}' does in {EIGENFREQUENCY_STUDY} and {FREQUENCY_RESPONSE_STUDY} "
            'studies. Disable the coupling to run it with the solid at rest under the film'))]
    texts = []
    reasons = {feature.name: _NOT_IN_TIME[feature.type] for feature in film_spec.features
               if feature.enabled and feature.type in _NOT_IN_TIME}
    if film.get('hole_filling') == 'automatic':
        reasons['hole_filling automatic'] = _NOT_IN_TIME['filled_volume']
    if reasons:
        listed = ', '.join(f"'{name}' ({text})" for name, text in reasons.items())
        texts.append(f"{listed} of '{film_spec.name}' is not known on a vibrating solid in time: remove it, or disable "
                     'the coupling')
    texts += [f"heat_physics of '{feature.name}' ({feature.type}) of '{film_spec.name}': the section of the vibrating "
              'solid does not warm in this run. Leave it empty; solid_heat_capacity and solid_conductance of '
              f'{HEATING_FEATURE} give the solid one temperature'
              for kind in (HEATING_FEATURE, 'substrate_conductance') for feature in _enabled(film_spec, kind)
              if (feature.params or {}).get('heat_physics')]
    lasers = _enabled(film_spec, LIGHT_DRIVE)
    if lasers and values['shift_per_displacement'] is None:
        texts.append(f"'{lasers[0].name}' ({LIGHT_DRIVE}) needs shift_per_displacement: how far the vibration of the "
                     'solid shifts the light. Type 0 if it does not (an even ring of light on a body that swings sideways or '
                     'tilts)')
    if solid.get('time_integration') != 'quasi_static':
        texts.append(f"the film steps the vibration of '{solid_spec.name}' itself: set its time_integration to "
                     'quasi_static')
    if film.get('time_tolerance') is not None:
        texts.append(f"time_tolerance of '{film_spec.name}' judges the film only, not the solid: leave it empty and "
                     'set time_step')
    if film.get('gravity') and film.get('up_direction') != 'out_of_plane':
        texts.append('gravity along the face of a vibrating solid is not known in time: set up_direction to '
                     'out_of_plane')
    warmed = [coupling.name for coupling in vctx.spec.couplings
              if coupling.enabled and coupling.target == solid_spec.name
              and coupling.type == 'heat_solid_thermal_strain']
    if warmed:
        texts.append(f"'{warmed[0]}': thermal expansion does not push the vibrating solid in this run: disable it")
    return [Issue('error', path, text) for text in texts]


def _boxes(vctx, names) -> list:
    """(x0, y0, x1, y1) of the drawn objects among names."""
    return [bounding_box(name, vctx.shapes) for name in names if name in vctx.shapes]


def _face_issues(vctx, path, solid_spec, film_spec, values) -> list:
    """A film seen from above and the section of its solid, side by side in one drawing: what the drawing alone says
    (the mesh tells the rest at the build: face_motion.SolidFace)."""
    issues, coated, solid = [], set(), set()
    if vctx.spec.dimensions != 2:
        return [Issue('error', path, f"'{film_spec.name}' is a film along a line: only one seen from above (2D, "
                                     'triangles) lies on a vibrating solid')]
    for feature in _enabled(film_spec, 'film'):
        coated.update(expand_entities(vctx.spec, feature.selection))
    for material, properties, _ in selected_material_data(vctx.spec, unresolved=True):
        if properties is None or any(properties.get(name) is not None for name in _ELASTIC):
            solid.update(expand_entities(vctx.spec, material.selection))
    part = sorted(coated & solid) or (['all'] if 'all' in coated | solid else [])
    if part:
        issues.append(Issue('error', path, f"'{part[0]}' carries the film of '{film_spec.name}' and is part of the "
                                           f"solid '{solid_spec.name}'. A {FLAT_FILM} is a view from above: draw it as "
                                           'an object of its own beside the section of the solid and give it no '
                                           'material. It takes the van der Waals coefficient of the solid under it'))
        return issues
    films, bodies = _boxes(vctx, coated), _boxes(vctx, solid)
    if not films or not bodies:                                     # reported at the drawing
        return issues
    x0, y0, x1, y1 = (pick(side) for pick, side in zip((min, min, max, max), zip(*films)))
    outer, low, high = max(box[2] for box in bodies), min(box[1] for box in bodies), max(box[3] for box in bodies)
    if (values['axis_x'] is None) != (values['axis_y'] is None):
        issues.append(Issue('error', path, 'axis_x and axis_y belong together: give both or none'))
        return issues
    x, y = (0.5 * (x0 + x1), 0.5 * (y0 + y1)) if values['axis_x'] is None else (values['axis_x'], values['axis_y'])
    reach = max(x - x0, x1 - x, y - y0, y1 - y)
    if reach > outer * (1.0 + 1e-6):
        issues.append(Issue('error', path, f"the film of '{film_spec.name}' reaches {reach:.4g} m from the axis at "
                                           f"x = {x:.4g} m, y = {y:.4g} m, but the solid '{solid_spec.name}' ends at "
                                           f'r = {outer:.4g} m: draw both with one radius, or move axis_x, axis_y'))
    height = values['face_height']
    if height is not None and not low < height <= high + 1e-6 * (high - low):
        issues.append(Issue('error', path, f"face_height {height:.4g} m is not in the section of '{solid_spec.name}', "
                                           f'which goes from y = {low:.4g} to {high:.4g} m'))
    return issues


def _validate_motion(vctx, coupling_spec, values):
    """Matching types on one element mesh, the same azimuthal order, both solved by a study of JOINT_STUDIES, a target above
    0, partners for the light, no feature of the film that takes its wall as at rest."""
    path = ('coupling', coupling_spec.name)
    solid_spec, solid_type = physics_and_type(vctx, coupling_spec.source)
    film_spec, film_type = physics_and_type(vctx, coupling_spec.target)
    if solid_type is None or film_type is None:                      # reported by the endpoint checks
        return []
    if film_spec.type not in _FILMS_OF.get(solid_spec.type, ()):
        return [Issue('error', path, f"'{solid_spec.name}' ({solid_spec.type}) and '{film_spec.name}' ({film_spec.type}) do "
                                     f'not describe the same body: {SOLID} (axisymmetric) goes with '
                                     f'{AXISYMMETRIC_FILM} or, on its upper face, {FLAT_FILM}; '
                                     f'{SOLID_3D} with {SURFACE_FILM}')]
    issues = [Issue('error', path, f"'{solid_spec.name}' runs on a rectangular-cell mesh: this coupling needs one triangle or "
                                   'tetrahedron mesh for both physics')
              ] if mesh_kind_of(vctx, solid_spec) == TENSOR_MESH else []
    in_time = vctx.study_type == TIME_DEPENDENT_STUDY
    if vctx.study_type not in JOINT_STUDIES and not in_time:
        issues.append(Issue('error', path,
                            f"joint vibrations are found by the {', '.join(JOINT_STUDIES)} studies and, under "
                                           f'{FLAT_FILM}, in a {TIME_DEPENDENT_STUDY} study (this '
                                           f'study: {vctx.study_type}): disable the coupling to run it with the solid at rest under '
                                           'the film'))
    listed = vctx.spec.study.solved_physics
    if isinstance(listed, list) and listed:
        left_out = [spec.name for spec in (solid_spec, film_spec) if spec.name not in listed]
        if left_out and (in_time or vctx.study_type in JOINT_STUDIES):
            issues.append(Issue('error', path, f"the study must solve both physics: add {', '.join(left_out)} to "
                                               'solved_physics'))
    others = [other.name for other in vctx.spec.couplings if other.enabled and other.type == coupling_spec.type
              and other.target == coupling_spec.target and other.name != coupling_spec.name]
    if others:
        issues.append(Issue('error', path, f"'{film_spec.name}' has another {coupling_spec.type} coupling ({others[0]}): one "
                                           'solid physics must hold all bodies that vibrate under one film'))
    beside = [other.target for other in vctx.spec.couplings if other.enabled and other.type == coupling_spec.type
              and other.source == coupling_spec.source and other.target != coupling_spec.target]
    if beside:
        issues.append(Issue('error', path, f"'{beside[0]}' joins the modes of '{solid_spec.name}' too: each film would "
                                           'know the solid without the helium of the other, and its modes would count '
                                           'twice. Coat all objects in one film physics'))
    solid, film = (vctx.values(kind.settings, spec.settings)
                   for kind, spec in ((solid_type, solid_spec), (film_type, film_spec)))
    if solid is None or film is None:                               # reported at the physics
        return issues
    flat = film_spec.type == FLAT_FILM
    issues += _solid_issues(path, solid_spec, solid)
    if solid_spec.type == SOLID:
        if not is_axisymmetric(solid):
            issues.append(Issue('error', path, f"'{film_spec.name}' ({film_spec.type}) needs a solid with geometry "
                                               f"'axisymmetric': change it in '{solid_spec.name}'"))
        elif flat:
            issues += _face_issues(vctx, path, solid_spec, film_spec, values)
        elif int(solid[AZIMUTHAL_ORDER_SETTING]) != int(film[AZIMUTHAL_ORDER_SETTING]):
            issues.append(Issue('error', path, f"azimuthal_order is {solid[AZIMUTHAL_ORDER_SETTING]} in '{solid_spec.name}' and "
                                               f"{film[AZIMUTHAL_ORDER_SETTING]} in '{film_spec.name}': only waves of the same "
                                               'order move each other'))
    typed = [] if flat else [param.name for param in FACE_PARAMS if values[param.name] is not None]
    if typed:
        issues.append(Issue('error', path, f"{', '.join(typed)} place a film seen from above ({FLAT_FILM}); that of "
                                           f"'{film_spec.name}' lies on the drawn solid: leave them empty"))
    driven = vctx.study_type == FREQUENCY_RESPONSE_STUDY
    if driven:
        issues += _driven_issues(path, film_spec, film)
    if in_time:
        issues += _in_time_issues(vctx, path, solid_spec, film_spec, solid, film, values)
        if film_spec.type != FLAT_FILM:
            return issues
    elif flat:
        light = vctx.study_type == EIGENFREQUENCY_STUDY and bool(_enabled(film_spec, TYPED_LIGHT))
        if light and values['shift_per_displacement'] is None:
            issues.append(Issue('warning', path, 'shift_per_displacement is not typed, so g0 of the joint modes stays '
                                                 'empty (light_coupling shows the part of the film). 0: the vibration '
                                                 'does not shift the light'))
        elif not light and values['shift_per_displacement'] is not None:
            issues.append(Issue('info', path, f'shift_per_displacement is read only beside a {TYPED_LIGHT}, in a '
                                              f'{TIME_DEPENDENT_STUDY} or {EIGENFREQUENCY_STUDY} study'))
    if not (driven or in_time) and not film['target_frequency'] > 0.0:
        issues.append(Issue('error', path, f"set target_frequency of '{film_spec.name}' above 0, near the joint mode wanted "
                                           f"(for one of the solid: its frequency in '{solid_spec.name}')"))
    if not in_time:
        issues += _no_light_issues(vctx, path, film_spec) if flat else _light_issues(vctx, path, solid_spec, film_spec)
        issues += _flow_issues(path, film_spec)
    damped = _enabled(film_spec, DAMPING_FEATURE) + _enabled(film_spec, FILM_TEMPERATURE_FEATURE)
    if damped and (_enabled(film_spec, 'filled_volume') or film.get('hole_filling') == 'automatic'):
        issues.append(Issue('error', path, f"'{damped[0].name}' ({damped[0].type}) of '{film_spec.name}' acts on the flow against "
                                           'the wall, which on a vibrating solid is known for the film only, not for the helium '
                                           'in full holes: remove one of the two (a loss factor of the solid still works)'))
    heating = _enabled(solid_spec, HEATING_FEATURE)
    if heating:
        issues.append(Issue('error', path, f"'{heating[0].name}' (light_heating) of '{solid_spec.name}' knows the "
                                           f"solid without its film. Use the light_heating of '{film_spec.name}' with "
                                           'a heat_physics instead: it pushes film and solid together, by evaporation '
                                           'and by thermal expansion'))
    # with it the joint modes hold the heat that their strain makes
    warmed = any((feature.params or {}).get('heat_physics') and (feature.params or {}).get('absorption_rate') != 0.0
                 for feature in _enabled(film_spec, HEATING_FEATURE) + _enabled(film_spec, 'substrate_conductance'))
    outside = [feature for kind in OUTSIDE_DAMPING for feature in _enabled(solid_spec, kind)
               if not (warmed and kind == 'thermoelastic_damping')]
    if outside:
        issues.append(Issue('warning', path, ', '.join(f"'{feature.name}' ({feature.type})" for feature in outside)
                            + f" of '{solid_spec.name}' is found for its own modes afterwards: Q of the joint modes "
                            'leaves it out and is too high by it (losses of the material: mechanical_loss_factor)'))
    unknown = [feature for feature in film_spec.features if feature.enabled and feature.type not in STILL_FEATURES
               and not (driven and feature.type in DRIVEN_FEATURES)
               and not (in_time and (feature.type in IN_TIME_FEATURES or feature.type in _NOT_IN_TIME))
               and not (flat and not driven and feature.type in _FLAT_STILL_FEATURES)
               and not (vctx.study_type == EIGENFREQUENCY_STUDY and feature.type == TYPED_LIGHT)]
    if unknown:
        issues.append(Issue('error', path, 'not known on a vibrating solid yet: '
                            + ', '.join(f"'{feature.name}' ({feature.type})" for feature in unknown)
                            + f" of '{film_spec.name}'. Remove or disable them, or the coupling"))
    return issues


MOTION_TYPE = CouplingType(
    MOTION_COUPLING, 'Vibration under the film (solid <-> superfluid film)', (SOLID, SOLID_3D),
    (AXISYMMETRIC_FILM, SURFACE_FILM, FLAT_FILM),
    summary='Solves the vibrations of a solid together with the waves of the superfluid helium on it: how much the helium '
            'lowers a mechanical frequency, modes that are part film, part solid, and how the two answer a drive.',
    description='The study (eigenfrequency, optomechanics, quantum_noise) solves the solid first; its modes (n_resonances or '
                'n_mechanical_modes around its own target_frequency) are then unknowns of the film, which returns the joint modes '
                'around the target_frequency of the film (> 0). The film is carried and stretched by the wall (surface divergence '
                'of the full displacement, tilt), its thickness change is measured from the moving wall; helium in filled holes '
                'is moved by their walls, that in inner corners (corner_helium) goes with the corner '
                'line; the surface tension of the displaced surface and gravity act back. Slow vibrations '
                'carry all helium along, fast ones only what moves along the normal. Modes of the solid that the list leaves out '
                'do not bend: give it enough resonances (the shift of a mode converges with their number). resonance_table gains '
                'solid_share (energy of the solid / total), solid_mode (the strongest mode of the bare solid), '
                'shift_from_solid and solid_displacement; joint modes are scaled to 1 m of the larger of thickness '
                'change and wall displacement. solid_mechanics (axisymmetric, triangles, the same azimuthal_order) '
                'with superfluid_film_axisymmetric; '
                'solid_mechanics_3d (tetrahedra) with superfluid_film_3d, mirror planes even; one film per solid. '
                'Vortices anywhere on a disk: solid_mechanics (axisymmetric, any azimuthal_order) with '
                'superfluid_film, a film seen from above on the flat upper face of the solid. Both are drawn in one 2D '
                'model on one triangle mesh: the section (r, z) at the left side, beside it the coated face as an '
                'object without a material (a circle of the radius of the solid). The coupling places the film '
                '(face_height, axis_x, axis_y). Loads of the solid, cos(azimuthal_order phi), point along x of the '
                'view, and its fields show that part of the motion. Helium on the rim and the underside and its flow '
                'there are left out: about half the helium of a thin disk. Light only as a typed_optical_resonance, in '
                'eigenfrequency and time_dependent studies (shift_per_displacement). That pair also runs in a '
                'time_dependent study: waves of any height, vortices that move, form and leave, and the solid in its '
                'vibration modes (both partners, so that vortices can turn its swing) move together, step by step; '
                'solid_motion of the film records it. Drives there: displacements and (azimuthal_order 0) loads of '
                'the solid as functions of t, pressure_signal, initial_mode, light_drive (with '
                'shift_per_displacement). The film takes its temperature there: film_temperature, evaporation, '
                'substrate_conductance, heat_signal and the heat of the light, also with vortices; the solid does not '
                'expand by it. '
                'A mechanical_loss_factor keeps its value for joint waves within a tenth of the frequency of the bare '
                'mode (to 0.5 %; it falls off far from it). Free '
                'rigid motions of the solid are left out (the log says so). Damping: Q of the joint modes from loss '
                'factors of the solid (even damping; not its thermoelastic or gas film damping), linear_damping of the '
                'film (acts on the superflow relative to the wall; not with full holes) and film_temperature with '
                'evaporation and substrate_conductance; loss_table gains '
                'q_solid, power_solid in a driven response. Light: film and solid each need an '
                'optomechanical_coupling to the same optical mode, with the same scattering; the '
                "film's table then holds the joint modes: g_om and g0 = both parts, added with their phases, in the columns "
                'g_om_film, g_om_solid, g0_film, g0_solid; that of the solid stays the one without helium. With '
                'scattering counter_propagating (r, z; azimuthal_order twice that of the light) '
                'counter_propagating_rate is the '
                'sum, its parts are rate_film and rate_solid. quantum_noise counts '
                'the joint modes only: baths go on the film. The film and its deformation by light at rest do not change the '
                'light solve nor press on the solid. Flow (persistent_current, spread_vortices around an axis; vortex, '
                'persistent_current in 3D): vortices stay where '
                'they are on the moving wall, the flow is felt by the film, by the wall that pushes and stretches it '
                'and by the solid as a gyroscope; vortex_splitting lists the joint modes. With superfluid_film in an '
                'eigenfrequency study vortex_motion with a duration moves them, swing shows how they turn the '
                'direction in which the solid swings, vortex_count counts them. frequency_response: the '
                'drives of the solid (its loads, displacements, base) and a pressure_drive of the film act on both '
                'together, probes and support results of the solid read the joint motion; the feature response_tensor '
                'of the film gives the motion along one direction per force along another. The solid then needs a '
                'support and constant moduli (losses: mechanical_loss_factor), sweep_method direct; not with a '
                'heat_physics in substrate_conductance, full holes, corner_helium or light. Heat of the light: the '
                'light_heating of the film (with heat_physics) pushes both together, that of the solid is refused. '
                'Heat of the film beside a flow: the entropy goes with the wall and the superflow relative to it '
                'leaves it behind, evaporation goes by the potential seen from the wall. '
                'Refused in all studies: flow with '
                 'light_heating (but in time), full holes, corner_helium or mirror planes; piezoelectric, guided, '
                'periodic or absorbing solids. Left out: pressure of the helium at rest on the solid, terms of film '
                'thickness / radius of the wall, change of the attraction by bending, strain that opens an inner '
                'corner, pressure of a flow on the solid (second order in its speed), sound in helium (warning above '
                'omega l / c1 = 0.3, error above 1) and gas.',
    params=FACE_PARAMS,
    create=_create_motion,
    validate=_validate_motion,
    joint_modes=True)


def _selftest_cases():
    """The moving wall SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from ..physics.superfluid.selftests_driven_wall import SUPERFLUID_DRIVEN_WALL_CASES
    from ..physics.superfluid.selftests_wall_flow import SUPERFLUID_WALL_FLOW_CASES
    from ..physics.superfluid.selftests_wall_in_time import SUPERFLUID_WALL_IN_TIME_CASES
    from ..physics.superfluid.selftests_wall_motion import SUPERFLUID_WALL_MOTION_CASES
    return (SUPERFLUID_WALL_MOTION_CASES + SUPERFLUID_WALL_FLOW_CASES + SUPERFLUID_DRIVEN_WALL_CASES
            + SUPERFLUID_WALL_IN_TIME_CASES)


def register(registry, physics):
    """The coupling type when both solid types and both film types are registered."""
    if not {SOLID, SOLID_3D, AXISYMMETRIC_FILM, SURFACE_FILM} <= set(physics.names):
        return
    registry.register_coupling(MOTION_TYPE)
    registry.register_selftests(_selftest_cases)
