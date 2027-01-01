"""Topic 'light' of the superfluid film types: the features optomechanical_coupling (shift and scattering of an optical
resonance by film waves), optical_deformation (the film at rest under stored light) and mechanical_bath, their
validation and their share of the estimates."""
# Pairs: an axisymmetric film with em_fdfd_bor (triangles), a film in 3D with em_fdfd_3d (tetrahedra), always on one mesh:
# no feature here declares located_refs, so the generic one-mesh rules hold. A film on a plane has no optical partner:
# its light is typed (definition_typed_light), which every film takes in place of optical_physics.
import dataclasses

from ...core.constants import FACES, FACES_3D, TRIANGLE_MESH
from ...core.mirror import mirror_faces, own_mirror_faces
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import coupled_optical_name, enabled_feature_entities
from ...model.definition_quantum import (BATH_PARAMS, FEEDBACK_COOLING_FEATURE, OPTICAL_MODE_PARAM, QUALITY_SOURCES,
                                         TEMPERATURE_PHYSICS_PARAM, quantum_optical_physics)
from ...model.schema import (EIGENFREQUENCY_STUDY, OPTOMECHANICAL_STUDIES, OPTOMECHANICS_STUDY, FeatureType, Issue, Param,
                             feature_path)
from ..mechanics.definition_common import half_drawing_issues
from ..mechanics.definition_quantum_mech import mechanical_bath_feature
from ..mechanics.optomechanics_open import OPTICAL_NORMALISATIONS
from .definition_common import (AXISYMMETRIC_TYPE_NAME, COUPLING_FEATURE, FILM_FEATURE, FILM_GRIDS,
                                SURFACE_TYPE_NAME, enabled, study_values)
from .definition_typed_light import typed_coupling_issues
from .definition_vortices import ring_flow_features
from .optomechanics import (COUNTER_PROPAGATING, DEFORMATION_COLUMNS, FILM_COLUMNS, FORWARD, JOINT_COLUMNS, RATE_COLUMN,
                            SCATTERING, TURNED_COLUMNS, FilmOptomechanicalCoupling, OpticalDeformation)
from .optics import FILM_WAVES, THIN_FILM_ERROR
from .sharp_edges import EDGE_ERROR

DEFORMATION_FEATURE = 'optical_deformation'
OPTICAL_PARTNER = {AXISYMMETRIC_TYPE_NAME: 'em_fdfd_bor', SURFACE_TYPE_NAME: 'em_fdfd_3d'}
_BOR_WALL_TYPES = ('pec', 'pmc')               # em_fdfd_bor z faces that may be mirror planes
PHOTON_NUMBER, STORED_ENERGY, CIRCULATING_POWER = 'photon_number', 'stored_energy', 'circulating_power'
_DRIVES = (PHOTON_NUMBER, STORED_ENERGY, CIRCULATING_POWER)
_STUDIES_TEXT = ' or '.join(OPTOMECHANICAL_STUDIES)
_AT_POINT = (('normalisation', ('point',)),)

# ---- params ----
_LIGHT_PARAMS = (
    Param('optical_physics', 'ref', '', label='Optical physics', ref_kind='physics',
          help='The physics whose resonance the film touches, on the same mesh: em_fdfd_bor (triangles) for an axisymmetric '
               'film, em_fdfd_3d (tetrahedra) for a film in 3D. The study solves it before the film. Its model holds the '
               'bare solid: the film is not drawn there.',
          tip='The light physics whose resonance touches the film.'),
    Param('optical_mode', 'int', 1, label='Optical resonance', min=1,
          help='Resonance number of its eigen-solve, nearest its wavelength first (em_fdfd_bor with azimuthal_orders: '
               'order by order). A resonance the study does not find leaves nan rows and a warning if another '
               'coupling of the film has its light; else, and in optical_deformation, it is an error.',
          tip='Which light resonance is used (1 = the first one found).'),
)
_MATERIAL_PARAMS = (
    Param('helium_permittivity', 'float', None, label='Helium permittivity', unit='1', min=1.0, optional=True,
          help='Relative permittivity of the film. Empty: that of the library material helium_4 (1.0573, Niemela and '
               'Donnelly 1995; optical experiments quote 1.058).',
          tip='Square of the refractive index of liquid helium.\n\nEmpty: the library value 1.057.'),
    Param('ambient_permittivity', 'float', None, label='Permittivity outside the film', unit='1', min=1.0, optional=True,
          help='Relative permittivity of the vacuum or gas over the film. Empty: what the optical model has there. A value '
               'more than 1 % off the optical model is refused: the film must not face another material.',
          tip='Of the vacuum or gas above the film.\n\nEmpty: taken from the light model.'),
    Param('effective_index', 'float', None, label='Effective index', unit='1', min=1.0, optional=True,
          help='Refractive index of the light along the surface, used only to estimate thickness_error = 1 - exp(-2 gamma d), '
               'gamma = k0 sqrt(n^2 - eps): the overlaps are taken at the surface of the solid, where the light is stronger '
               'than at the surface of the film. Empty: |M| / (k0 r) of an em_fdfd_bor resonance of order M (a lower bound '
               'of the error), the index of the coated solid with em_fdfd_3d (an upper one). It never changes the coupling.',
          tip='Only for the estimate of the thin-film error.\n\nEmpty: a value found from the light itself.'),
)
TYPED_PARAM = Param(
    'typed_resonance', 'ref', None, label='Typed resonance', ref_kind='feature', optional=True,
    help="'film.feature' key of a typed_optical_resonance on this film, in place of optical_physics: the light is then "
         "given "
         'by its frequency, linewidth and shift per film thickness, and nothing is solved for it. Exactly one of the '
         'two is needed. With it scattering is forward and optical_mode 1.',
    tip="A 'Typed light resonance' entry of this film, used instead of a light model.")
_COUPLING_PARAMS = (
    dataclasses.replace(_LIGHT_PARAMS[0], optional=True, help=_LIGHT_PARAMS[0].help + ' Empty with a typed_resonance.'),
    _LIGHT_PARAMS[1], TYPED_PARAM,
    Param('scattering', 'choice', FORWARD, label='What the film does to the light', choices=SCATTERING,
          choice_labels=((FORWARD, 'Shifts its frequency'), (COUNTER_PROPAGATING, 'Reflects it around the ring')),
          help='forward: a thicker film lowers the frequency of the resonance (dispersive coupling g0). Light that travels '
               'around the axis feels the mean over the ring, so only film waves of azimuthal_order 0 count (others: '
               'exactly 0; em_fdfd_3d: standing light, any wave). counter_propagating (em_fdfd_bor only): the film ripple '
               'scatters the resonance of order M into its partner that travels the other way. Only film waves of order 2 M '
               'match, so set azimuthal_order of the film to twice that of the optical physics. The film order is a '
               'setting, not taken from the light, because the film model is built before the light is solved: a mismatch '
               'is an error here, or for a list of optical orders before the film is solved.',
          tip='- Shifts its frequency: rings moving in and out change the path of the light.\n'
              '- Reflects it around the ring: a wave with twice as many crests as the light has around the axis turns the '
              'light around (Brillouin scattering).'),
    Param('film_wave', 'choice', 'travelling', label='Film wave', choices=FILM_WAVES,
          choice_labels=(('travelling', 'Travelling around the axis'), ('standing', 'Standing pattern')),
          visible_if=(('scattering', (COUNTER_PROPAGATING,)),),
          help='travelling: one wave exp(-j m phi), the pair b, b\' of opposite waves each with this rate, mass from the '
               'ring integrals. standing: one pattern cos(m phi) at rest: half that mass and 1 / sqrt(2) of the rate (the '
               'patterns cos and sin together scatter as much). Vortices and persistent currents give the two opposite '
               'waves different frequencies: no pattern stands still, only travelling is accepted.',
          tip='A single wave running around, or a pattern that stands still (its vacuum rate is smaller by the square root '
              'of 2).'),
    Param('normalisation', 'choice', 'max', label='Thickness reference', choices=('max', 'point'),
          choice_labels=(('max', 'Largest thickness change'), ('point', 'At a point')),
          help='Where the thickness change for effective_mass, zero_point_motion and g_om is measured. g0 and the '
               'counter-propagating rate do not depend on it.',
          tip='Where the thickness change used for the mass and the coupling per metre is measured.\n\nThe vacuum coupling '
              'rate does not depend on it.'),
    *(Param(f'reference_{axis}', 'float', 0.0, label=f'Reference {axis}', unit='m', visible_if=_AT_POINT,
            help='Of the reference point; the nearest film point is taken, within one element.'
                 + (' 3D only.' if axis == 'z' else ''),
            tip=f'{axis} of the point where the thickness change is measured.') for axis in 'xyz'),
    *_MATERIAL_PARAMS,
    Param('mechanical_quality_factor', 'float', None, label='Quality factor of the waves', unit='1', min=0.0,
          min_exclusive=True, optional=True,
          help='For waves the film model leaves undamped: single_photon_cooperativity, and a mechanical_bath without a '
               'quality_factor. A damping feature of the film wins.',
          tip='How many oscillations a wave lasts, for example measured. Used where no damping is modelled.'),
    Param('optical_normalisation', 'choice', 'automatic', label='Optical normalisation', choices=OPTICAL_NORMALISATIONS,
          choice_labels=(('automatic', 'Automatic'), ('open', 'Open or lossy cavity'), ('closed', 'Closed cavity')),
          help='closed: |E|^2 products and the energy in the window, exact without loss, relative error about 1 / Q. open: '
               'first-order change of the complex eigenfrequency (unconjugated products, norm over the absorbing layers): '
               'g_om its real part, dkappa_dx twice its imaginary part. automatic: open for a resonance with a finite Q; '
               'closed with a note where the open form does not exist.',
          tip='How the light mode is normalised. Automatic suits leaking and closed resonators alike.'),
)
# {param: default} of what a film on a plane or a line, whose light is always typed, does not offer
_NOT_ON_PLANES = {param.name: param.default for param in _COUPLING_PARAMS if param.name in (
    'optical_physics', 'optical_mode', 'scattering', 'film_wave', 'optical_normalisation')}
_GIVEN = {kind: (('drive', (kind,)),) for kind in _DRIVES}
_DEFORMATION_PARAMS = (
    *_LIGHT_PARAMS,
    Param('drive', 'choice', PHOTON_NUMBER, label='Amount of light', choices=_DRIVES,
          choice_labels=((PHOTON_NUMBER, 'Number of photons'), (STORED_ENERGY, 'Stored energy'),
                         (CIRCULATING_POWER, 'Circulating power')),
          help='What says how much light the resonance holds, in the whole body.', tip='How the stored light is given.'),
    Param('photon_number', 'float', 1.0e4, label='Number of photons', unit='1', min=0.0, visible_if=_GIVEN[PHOTON_NUMBER],
          help='Mean photon number of the resonance; energy = number x hbar omega.', tip='Photons in the resonator.'),
    Param('stored_energy', 'float', 1.0e-15, label='Stored energy', unit='J', min=0.0, visible_if=_GIVEN[STORED_ENERGY],
          help='Optical energy in the resonance.', tip='Light energy in the resonator.'),
    Param('circulating_power', 'float', 1.0e-3, label='Circulating power', unit='W', min=0.0,
          visible_if=_GIVEN[CIRCULATING_POWER], help='Power running around the ring; energy = power / free_spectral_range.',
          tip='Optical power running around the resonator.'),
    Param('free_spectral_range', 'float', 1.0e12, label='Free spectral range', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=_GIVEN[CIRCULATING_POWER],
          help='Frequency distance of neighbouring orders = 1 / round-trip time.',
          tip='Frequency distance between neighbouring resonances of the ring.'),
    *_MATERIAL_PARAMS,
)


# ---- apply and results ----
def library_permittivity() -> float:
    """eps_r of the library's liquid helium."""
    from ...materials import HELIUM_4
    return float(HELIUM_4.optical['eps_r'])


def _film_permittivity(values) -> float:
    given = values['helium_permittivity']
    return library_permittivity() if given is None else float(given)


def _apply_coupling(ctx, solver, feature_spec, values, selection):
    point = None
    if values['normalisation'] == 'point':
        axes = 'xyz'[:ctx.spec.dimensions]
        point = tuple(float(values[f'reference_{axis}']) for axis in axes)
    values = {**_NOT_ON_PLANES, **values}
    typed = values['typed_resonance']
    if not (typed or values['optical_physics']):
        raise ValueError(f"{COUPLING_FEATURE} '{feature_spec.name}': {_NO_LIGHT}")
    coupling = FilmOptomechanicalCoupling(
        feature_spec.name, typed or values['optical_physics'], values['optical_mode'],
        eps_helium=_film_permittivity(values), eps_ambient=values['ambient_permittivity'],
        scattering=values['scattering'], film_wave=values['film_wave'],
        reference_point=point, effective_index=values['effective_index'],
        quality_factor=values['mechanical_quality_factor'], optical_normalisation=values['optical_normalisation'],
        film_order=solver.azimuthal_order,
        typed_light=(lambda: solver.typed_lights[typed.rpartition('.')[2]]) if typed else None)
    solver.optomechanical_couplings.append(coupling)
    return coupling


_NO_LIGHT = ('needs its light: name an optical_physics (a film on a drawn solid), or in typed_resonance a '
             'typed_optical_resonance of this film')


def _coupling_result(session, solver, coupling, feature_spec, options):
    if coupling.table is None:
        raise ResultNotSolved(f"not solved yet: {coupling.label} needs an {_STUDIES_TEXT} study")
    return coupling.table


def drive_values(values) -> dict:
    """optics.stored_photon_energy keywords of an optical_deformation feature."""
    chosen = {values['drive']: float(values[values['drive']])}
    if values['drive'] == CIRCULATING_POWER:
        chosen['free_spectral_range'] = float(values['free_spectral_range'])
    return chosen


def _apply_deformation(ctx, solver, feature_spec, values, selection):
    load = OpticalDeformation(feature_spec.name, values['optical_physics'], values['optical_mode'], drive_values(values),
                              eps_helium=_film_permittivity(values), eps_ambient=values['ambient_permittivity'],
                              effective_index=values['effective_index'])
    solver.add_static_potential(feature_spec.name, load.potential)
    solver.optical_loads.append(load)
    return load


def _deformation_result(session, solver, load, feature_spec, options):
    return load.result(solver)


# ---- validation ----
def _optical_spec(vctx, physics_spec, values, path) -> tuple:
    """(PhysicsSpec, its resolved settings) of the named optical physics, and the issues of the pair; (None, None, issues)
    when it is no partner of the film."""
    name = values['optical_physics']           # an empty or unknown name: the generic 'ref' check
    optical = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    if optical is None:
        return None, None, []
    partner = OPTICAL_PARTNER[physics_spec.type]
    if optical.type != partner:
        return None, None, [Issue('error', path, f"optical physics '{name}' is {optical.type}: a {physics_spec.type} pairs "
                                                 f'with {partner}')]
    settings = vctx.values(vctx.registry.physics_type(optical.type).settings, optical.settings)
    if settings is None:
        return None, None, []                  # reported at that physics
    issues = []
    if physics_spec.type == AXISYMMETRIC_TYPE_NAME:
        for face in mirror_faces(vctx.spec):
            if face in FACES and settings.get(f'bc_{face}') not in _BOR_WALL_TYPES:
                issues.append(Issue('error', path, f"{face} is a mirror plane of the model, but '{name}' has no pec or pmc "
                                                   'wall there: its light is not the mirrored one. Set that wall, or remove '
                                                   'the symmetry face'))
    else:
        periodic = [face for face in FACES_3D if settings.get(f'bc_{face}') == 'periodic']
        if periodic:
            issues.append(Issue('error', path, f"'{name}' has periodic faces ({', '.join(periodic)}): the overlap of a Bloch "
                                               'resonance with a film is not modelled'))
        own = own_mirror_faces(optical)
        for face in mirror_faces(vctx.spec):
            if face not in own:
                issues.append(Issue('error', path, f"{face} is a mirror plane of the model, but '{name}' has no symmetric or "
                                                   'antisymmetric face there: its light is not the mirrored one. Make that '
                                                   'face a mirror of the light too, or remove the symmetry'))
    found = study_values(vctx.spec, vctx.registry, vctx.parameters).get('n_optical_resonances')
    orders = settings.get('azimuthal_orders') or ()
    if found is not None and values['optical_mode'] > int(found) * max(len(orders), 1):
        issues.append(Issue('error', path, f"optical_mode {values['optical_mode']} is more than the study solves "
                                           f'(n_optical_resonances {found}'
                                           + (f' for each of {len(orders)} orders)' if orders else ')')))
    return optical, settings, issues


def _optical_orders(settings) -> list:
    """Azimuthal orders the optical physics solves."""
    listed = settings.get('azimuthal_orders') or ()
    return [int(order) for order in listed] or [int(settings.get('azimuthal_order') or 0)]


def _standing_issues(vctx, physics_spec, path) -> list:
    """A standing pattern on a film that flows. Several coated objects may be several film parts, and a wave on a part
    without flow stands still: the run judges every wave (FilmOptomechanicalCoupling.evaluate)."""
    flowing = ring_flow_features(vctx, physics_spec)
    if not flowing:
        return []
    coated = {name for _, names in enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,)) for name in names}
    return [Issue('error' if len(coated) < 2 else 'warning', path,
                  f"film_wave standing: the flow of {', '.join(repr(feature.name) for feature in flowing)} gives the "
                  'waves that run with and against it different frequencies, so no pattern stands still'
                  + ('' if len(coated) < 2 else ' (on another film part one may: the run refuses the first wave that '
                                                'does not)')
                  + '. Set film_wave to travelling, or disable the flow')]


def _validate_coupling(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.study_type == EIGENFREQUENCY_STUDY:
        issues.append(Issue('info', path, f"the result light_coupling of '{physics_spec.name}' has g0 of every wave; "
                                          f'the full table comes from an {OPTOMECHANICS_STUDY} study'))
    elif vctx.study_type not in OPTOMECHANICAL_STUDIES and not enabled(physics_spec, 'light_drive'):
        issues.append(Issue('warning', path, f'filled only by an {_STUDIES_TEXT} study (this model runs {vctx.study_type}): '
                                             'its result will be missing'))
    if values['normalisation'] == 'point' and vctx.spec.dimensions != 3 and vctx.domain_size is not None:
        size_x, size_y = vctx.domain_size
        if not (0.0 <= values['reference_x'] <= size_x
                and (vctx.spec.dimensions == 1 or 0.0 <= values['reference_y'] <= size_y)):
            issues.append(Issue('error', path, 'the reference point lies outside the drawing'))
    values = {**_NOT_ON_PLANES, **values}
    if values['typed_resonance']:
        return issues + typed_coupling_issues(vctx, physics_spec, values, path)
    if not values['optical_physics']:
        return [*issues, Issue('error', path, _NO_LIGHT)]
    counter = values['scattering'] == COUNTER_PROPAGATING
    if counter and physics_spec.type != AXISYMMETRIC_TYPE_NAME:
        issues.append(Issue('error', path, 'scattering counter_propagating needs light that travels around an axis: an '
                                           f'{AXISYMMETRIC_TYPE_NAME} with em_fdfd_bor. In 3D the resonances are standing '
                                           'waves; use forward'))
        return issues
    if counter and values['film_wave'] == 'standing':
        issues += _standing_issues(vctx, physics_spec, path)
    optical, settings, pair_issues = _optical_spec(vctx, physics_spec, values, path)
    issues += pair_issues
    if optical is None or physics_spec.type != AXISYMMETRIC_TYPE_NAME:
        return issues
    coated = [entity for _, entities in enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,))
              for entity in entities]
    issues += half_drawing_issues(vctx, optical.name, settings, coated, path)
    film_settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    if film_settings is None:
        return issues
    order, orders = int(film_settings['azimuthal_order']), _optical_orders(settings)
    if counter:
        needed = sorted({2 * abs(value) for value in orders if value})
        if not needed:
            issues.append(Issue('error', path, f"'{optical.name}' has azimuthal order 0: light that does not travel around "
                                               'the axis has no counter-propagating partner'))
        elif order not in needed:
            issues.append(Issue('error', path, f"only film waves of twice the optical order scatter '{optical.name}' into "
                                               f"its partner: set azimuthal_order of '{physics_spec.name}' to "
                                               f"{' or '.join(map(str, needed))} (now {order})"))
    elif order:
        issues.append(Issue('warning', path, f"film waves of azimuthal order {order} do not shift '{optical.name}' (g0 is "
                                             'exactly 0: the light averages over the ring); use azimuthal_order 0, or '
                                             'scattering counter_propagating with twice the optical order'))
    return issues


def _validate_deformation(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    if vctx.study_type not in OPTOMECHANICAL_STUDIES:
        return [Issue('warning', path, f'has no effect in this study: the light is solved only in an {_STUDIES_TEXT} study')]
    _, _, issues = _optical_spec(vctx, physics_spec, values, path)
    if not (enabled(physics_spec, COUPLING_FEATURE) and vctx.spec.study.solves(physics_spec.name)):
        issues.append(Issue('error', path, f'needs an enabled {COUPLING_FEATURE} on this film: without one the film is '
                                           'solved as a background, before the light'))
    solved = set(quantum_optical_physics(vctx.spec)) | {
        coupled_optical_name(feature) for physics in vctx.spec.physics
        for feature in enabled(physics, COUPLING_FEATURE)}
    if values['optical_physics'] and values['optical_physics'] not in solved:
        issues.append(Issue('error', path, f"the study does not solve the resonances of '{values['optical_physics']}': name "
                                           f'it in an {COUPLING_FEATURE} too'))
    return issues


# ---- heat bath of the waves ----
_FILM_BATH_TEXTS = {
    'bath_temperature': dict(
        default=None, optional=True,
        help='Temperature [K] of the bath of every listed wave when temperature_physics is empty. Empty: the temperature '
             'setting of the film, or that of its waves where a heat physics or steady_photons warm it. 0 = no '
             'thermal phonons.',
        tip='Temperature of the surroundings the waves exchange heat with.\n\nEmpty: the temperature of the film.'),
    TEMPERATURE_PHYSICS_PARAM: dict(
        help="A heat physics on the same mesh, solved as a background physics: each wave's bath temperature is the mean of "
             'the temperature just inside the solid under the film, weighted by the energy density of the wave '
             '(weighting). It does not change the film itself, whose temperature is a setting. Empty: bath_temperature.'),
    'weighting': dict(
        choice_labels=(('dissipation', 'Where the wave loses energy'), ('strain', 'Where the surface moves'),
                       ('kinetic', 'Where the helium flows')),
        help='Weight of the temperature mean (temperature_physics only): kinetic = 1/2 rho_s h |grad phi|^2, strain = the '
             'surface energy 1/2 (rho f |eta|^2 + sigma |grad eta|^2), dissipation = the kinetic one, because friction in '
             'the film acts on the flow (losses by heat, film_temperature, are not located).',
        tip='Which parts of the film count most in the averaged temperature.'),
    'quality_factor': dict(
        help='Q of every listed wave; 0 = from the damping features of the film, else the mechanical_quality_factor of its '
             'optomechanical_coupling; none of them fails the run naming the wave.',
        tip='Fixed quality factor of the listed waves; 0 takes it from the damping of the film.')}


def _apply_film_bath(ctx, solver, feature_spec, values, selection):
    """The solids' bath with the film's own temperature filled in where none is given, also that of a film which light
    warms (light_rest)."""
    if values['bath_temperature'] is not None:
        return _SOLID_BATH.apply(ctx, solver, feature_spec, values, selection)
    runtime = _SOLID_BATH.apply(ctx, solver, feature_spec,
                                {**values, 'bath_temperature': float(solver.helium.temperature)}, selection)
    solver.film_heat.laws.append(lambda temperature: runtime.record.values.update(bath_temperature=temperature))
    return runtime


_SOLID_BATH = mechanical_bath_feature(FILM_GRIDS, 'of a superfluid film')
MECHANICAL_BATH = dataclasses.replace(
    _SOLID_BATH,
    params=tuple(dataclasses.replace(param, **_FILM_BATH_TEXTS.get(param.name, {})) for param in BATH_PARAMS),
    summary='Lists the quality factor, bath temperature and number of thermal quanta of the film waves: the heat bath the '
            'quantum noise study couples each wave to.',
    description='The thermal bath of film resonances first_mode .. first_mode + n_modes - 1 of the last eigen-solve. Q in '
                'this order: quality_factor (> 0), the damping features of the film, the mechanical_quality_factor of an '
                'optomechanical_coupling; none fails the run naming the wave. Temperature: bath_temperature, else that of '
                'the film, or with temperature_physics the mean of a heat physics under the film. n_th = 1 / expm1(hbar '
                "Omega / (k_B T)). Result 'table' as for a solid, with extras quality_sources "
                f"({' / '.join(QUALITY_SOURCES)}) and temperature_sources. {EIGENFREQUENCY_STUDY} and "
                f'{OPTOMECHANICS_STUDY}: evaluated when the result is read; quantum_noise: by its bath stage (the film needs '
                'an optomechanical_coupling there), and a cavity_drive appends its cooling columns, or with scattering '
                'counter_propagating those of the waves with and against the light. '
                f'{FEEDBACK_COOLING_FEATURE} of film waves is not offered. On a vibrating solid the resonances are the joint '
                'modes (without temperature_physics): the solid itself takes no bath.',
    apply=_apply_film_bath)

# ---- features ----
_COUPLING = FeatureType(
    COUPLING_FEATURE, 'Optomechanical coupling', 'monitor', None, params=_COUPLING_PARAMS, result_kind='table',
    summary="Computes how strongly each film wave shifts or reflects a light resonance (vacuum coupling rate) in an "
            "'Optomechanics' or 'Quantum noise' study. An eigenfrequency study gives the main numbers by itself.",
    description=(
        'Vacuum coupling of one optical resonance to every film wave of the study. The film surface moves by eta along the '
        'normal: helium replaces the vacuum or gas outside, d omega = -(omega / 2) int eta eps0 [(eps_h - eps_a) |E_par|^2 + '
        '(1 / eps_a - 1 / eps_h) |D_n / eps0|^2] dA / int eps0 eps |E|^2 dV, with the light of the bare solid just outside '
        'its surface (the film is no layer of the optical model: thin film, thickness_error estimates what that costs, a '
        f'warning follows above {THIN_FILM_ERROR:.0%}, nothing is corrected). '
        'Light peaks at sharp edges of the solid, and the mesh misses part of that: edge_error is the estimated '
        'relative error of g0 or of the scattering rate of each wave (0 without sharp edges). It holds for quadratic '
        'light elements (with linear ones the true error is up to twice as large). '
        f'From {EDGE_ERROR:.0%} on a warning names the edges and the element size they need, except for waves that '
        'hardly couple. '
        'Ever finer elements give the number of an ideally sharp edge under a thin film. Within one film thickness '
        'of an edge no film is thin. With wall_curvature (the default) surface tension thins the film there and holds '
        'it still, so the peak of the light and the radius of the edge matter little; without it an even film moves '
        'in the peak and the rate comes out too large. Example: 10 nm on a silicon disk of radius 2 um and thickness '
        '0.22 um scatter light of order 13 at 5.2 kHz with sharp edges and at 5.1 kHz with edges rounded by 5 nm; '
        'without wall_curvature at 16 kHz. '
        'The light may also be typed (typed_resonance): its shift is then taken as it is, thickness_error and '
        'edge_error are 0, dkappa_dx is not known. '
        "Result 'table', one row per wave, with the columns of the coupling of a solid: frequency, effective_mass, "
        'zero_point_motion, g_om = d omega / d eta at the reference, g0 = g_om x_zpf / 2 pi [Hz], dkappa_dx, g_kappa, '
        'g0_closed; mechanical_mode = resonance_number of the resonance_table (with vortices '
        'counter_clockwise_resonance or clockwise_resonance of vortex_splitting, never its resonance_at_rest); '
        'g_om_moving_boundary = g_om; photoelastic, dn_eff_dx and brillouin_gain NaN; further columns '
        f"{', '.join(name for name, _ in FILM_COLUMNS)}. Scattering forward fills g_om and g0 (signed: a thicker film "
        f'lowers the frequency) and single_photon_shift = g0^2 / Omega; counter_propagating fills {RATE_COLUMN} = the rate '
        'g / 2 pi of H = hbar g a+^dagger a- (b + b\'^dagger) + h.c. between the two light waves around the axis (it is no '
        'frequency shift, so g_om and g0 are NaN; a cavity_drive then gives the light both ways around the axis and '
        'its sidebands). rate_over_linewidth = rate / kappa, '
        'single_photon_cooperativity = 4 rate^2 / (kappa Gamma) (inf without optical or mechanical loss). Masses are of the '
        'whole body (x 2 per mirror plane); at azimuthal order m >= 1 those of the travelling wave. Extras: '
        'uniform_g_om [rad/s/m] (the shift per metre of a uniform thickness change, free surfaces of full holes '
        'included); '
        'helium_optical_shift [Hz] and helium_wavelength_shift [m] by all the helium at rest = film_optical_shift + '
        'filling_optical_shift [Hz] (scalar outputs, see there) + corner_optical_shift [Hz] (only with corner_helium, '
        'whose part in g_om and g0 is counted like that of the film); film_wave, helium_permittivity, '
        'ambient_permittivity, optical_azimuthal_order, mechanical_azimuthal_order, '
        'optical_q_factor, notes, other_resonances (as for a solid). On a vibrating solid (coupling '
        'solid_superfluid_motion) the rows are the joint modes, also those that are mostly solid: the solid needs '
        'an optomechanical_coupling with the same optical_physics, optical_mode, optical_normalisation and scattering, '
        'whose '
        'moving boundary '
        'and photoelastic part count for each mode with its amplitude and sign. Further columns '
        f"{', '.join(name for name, _ in JOINT_COLUMNS)}: g_om and g0 are the sums of their parts; g_om_photoelastic is the "
        "solid's, g_om_moving_boundary the rest; per metre of the larger of thickness change and wall displacement. "
        "With "
        f"counter_propagating light they are NaN and {' + '.join(name for name, _ in TURNED_COLUMNS)} = {RATE_COLUMN}. "
        'With vortices or currents the waves are running ones and their parts add up with their phases. Where the '
        'parts cancel a note says so: what is left has the errors of both.'),
    apply=_apply_coupling, result=_coupling_result, validate=_validate_coupling, grids=(TRIANGLE_MESH,))
_DEFORMATION = FeatureType(
    DEFORMATION_FEATURE, 'Deformation by light', 'domain_condition', None, params=_DEFORMATION_PARAMS, result_kind='table',
    summary='Steady pull of stored light on the film: helium collects where the light is strong. The waves and their coupling '
            'are then those of the deformed film.',
    description=(
        f'In an {_STUDIES_TEXT} study: after the light is solved, its potential per mass mu_opt = -(eps0 / 4 rho) [(eps_h - '
        'eps_a) |E_par|^2 + (1 / eps_a - 1 / eps_h) |D_n / eps0|^2] at the given amount of light joins the static film '
        'equation, before the film waves are solved. Exact dual of the pull: N hbar d omega = int rho mu_opt eta dA. One way: '
        'the light is not solved again on the deformed film, the photon number is what you type (cavity_drive does not set '
        'it), and at a held mean thickness or volume the helium comes from the rest of the film. Light that travels around '
        f"the axis pulls evenly around it. Result 'table', one row: {', '.join(name for name, _ in DEFORMATION_COLUMNS)} "
        '(optical_shift = the frequency shift of the resonance by the change of thickness). A warning follows where '
        'the pull peaks at sharp edges the mesh does not resolve (edge_error of optomechanical_coupling); '
        'optical_shift is off by about twice the error it names.'),
    apply=_apply_deformation, result=_deformation_result, validate=_validate_deformation, grids=(TRIANGLE_MESH,))

_SHIFT_TEXT = ('optomechanics studies, first optomechanical_coupling: change of the {what} by all the helium at rest '
               'against the solid without helium [{unit}]{more}')
FLAT_SCALARS = SURFACE_SCALARS = AXISYMMETRIC_SCALARS = {
    'helium_optical_shift': _SHIFT_TEXT.format(
        what='frequency of the optical resonance', unit='Hz', more=', < 0: lower. First order: the film (pull of the '
        'light x thickness at rest; at the free surface of a full hole the height of its dip), the helium inside '
        'full holes and that of corner_helium. It does not matter whether the holes are painted helium_4 or empty in '
        'the light model; the film is never drawn there. The film part is overstated by about half of '
        'thickness_error, that of the holes is good to '
        'eps_helium - 1, about 6 %'),
    'helium_wavelength_shift': _SHIFT_TEXT.format(
        what='vacuum wavelength of the optical resonance', unit='m', more=', > 0: longer (= -wavelength x '
        'helium_optical_shift / frequency). Sweep the amount of helium to compare it with a measured shift: the light '
        'is solved again at every value')}
FEATURES = (MECHANICAL_BATH,)
AXISYMMETRIC_FEATURES = SURFACE_FEATURES = (_COUPLING, _DEFORMATION)
_PLANE_COUPLING = dataclasses.replace(
    _COUPLING, params=tuple(param for param in _COUPLING_PARAMS if param.name not in _NOT_ON_PLANES), grids=FILM_GRIDS,
    description='On a plane or a line the light is always typed (typed_resonance: a typed_optical_resonance of this '
                'film; no light model follows the drawn plane). ' + _COUPLING.description)
FLAT_FEATURES = (_PLANE_COUPLING,)
AXISYMMETRIC_STUDIES = OPTOMECHANICAL_STUDIES
FLAT_STUDIES = SURFACE_STUDIES = (OPTOMECHANICS_STUDY,)       # em_fdfd_3d and typed light have no cavity_drive


def validate(vctx, physics_spec, values) -> list:
    """One film cannot tell a drive which of two couplings to the same light it means."""
    seen, issues = {}, []
    for feature in enabled(physics_spec, COUPLING_FEATURE):
        params = feature.params if isinstance(feature.params, dict) else {}
        key = (params.get(TYPED_PARAM.name) or params.get('optical_physics'), params.get(OPTICAL_MODE_PARAM, 1),
               params.get('scattering', FORWARD))
        if key[0] and key in seen:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"repeats '{seen[key]}': the same light and scattering; disable one"))
        seen.setdefault(key, feature.name)
    return issues


def set_up(ctx, solver, physics_spec, values) -> None:
    """Whole film / drawn part of a model with mirror planes (the 3D film sets it itself)."""
    if physics_spec.type == AXISYMMETRIC_TYPE_NAME:
        solver.mirror_axes = tuple('xy'.index(face[0]) for face in mirror_faces(ctx.spec))
        solver.mirror_factor = float(2 ** len(solver.mirror_axes))
