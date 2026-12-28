"""Topic 'typed light' of the superfluid film types: the feature typed_optical_resonance, a light resonance given by its
numbers in place of a light model, and what an optomechanical_coupling that reads it needs."""
# Runtime and what is not known without a field: typed_light. The feature adds no unknown and no solve: the estimates of
# the coupling (definition_estimates) hold.

from ...core.mirror import mirror_faces
from ...model.schema import (EIGENFREQUENCY_STUDY, OPTOMECHANICAL_STUDIES, OPTOMECHANICS_STUDY, TIME_DEPENDENT_STUDY,
                             FeatureType, Issue, Param, feature_path)
from .definition_common import (AXISYMMETRIC_TYPE_NAME, COUPLING_FEATURE, FILM_GRIDS, FILM_TYPE_NAME,
                                MOTION_COUPLING, at_points, enabled)
from .definition_corners import CORNER_FEATURE
from .definition_filling import AUTOMATIC, FILLED_FEATURE
from .typed_light import TYPE_LABEL as TYPED_LIGHT_FEATURE
from .typed_light import light_share, typed_resonance

_LEAST_SHARE, _LARGEST_SHARE = 1e-3, 1.0     # typed_light.light_share outside of which a warning asks for the units
_NEEDED = ('shift_per_thickness', 'linewidth')


def _apply(ctx, solver, feature_spec, values, selection):
    missing = [name for name in _NEEDED if values[name] is None]
    if missing:
        raise ValueError(f"{TYPED_LIGHT_FEATURE} '{feature_spec.name}': needs {' and '.join(missing)}")
    return typed_resonance(solver, values['optical_frequency'], values['shift_per_thickness'], values['linewidth'],
                           lambda points: at_points(ctx, values['light_profile'], points), name=feature_spec.name,
                           width_across=values['width_across'])


def _validate(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = [Issue('error', path, f'needs {name}') for name in _NEEDED if values[name] is None]
    shift, frequency = values['shift_per_thickness'], values['optical_frequency']
    if shift is not None and not shift < 0.0:
        issues.append(Issue('error', path, 'shift_per_thickness must be below 0: helium in place of vacuum lowers the '
                                           'frequency of a resonance. Give the measured or computed size with a minus '
                                           'sign'))
    elif shift is not None:
        from .definition_optomechanics import library_permittivity
        share = light_share(frequency, shift, library_permittivity())
        if not _LEAST_SHARE <= share <= _LARGEST_SHARE:
            issues.append(Issue('warning', path, (
                f'a shift of {shift:.4g} Hz per metre of film at {frequency:.4g} Hz means '
                + ('hardly any light at the film' if share < _LEAST_SHARE else 'more light at the film than there is')
                + f' ({share:.2g} of the energy within a wavelength / 2 pi of it; 0.05 to 0.3 is usual). Check the '
                  'units: 1 GHz per nm is 1e18 Hz/m')))
    if vctx.spec.dimensions == 1 and values['width_across'] is None:
        issues.append(Issue('error', path, 'a 1D model is a strip: give width_across, its size across the line, which '
                                           'the mass of the waves needs'))
    if physics_spec.type == FILM_TYPE_NAME and mirror_faces(vctx.spec):
        issues.append(Issue('error', path, 'needs the whole film: the mass of a film on a plane is that of the drawn '
                                           'part. Draw all of it and remove the symmetry'))
    name = f'{physics_spec.name}.{feature_spec.name}'
    if vctx.study_type != EIGENFREQUENCY_STUDY and not any(          # there the result light_coupling reads it
            isinstance(feature.params, dict) and feature.params.get('typed_resonance') == name
            for feature in enabled(physics_spec, COUPLING_FEATURE)):
        issues.append(Issue('warning', path, f"no {COUPLING_FEATURE} of this film reads it (typed_resonance '{name}')"))
    return issues


def typed_coupling_issues(vctx, physics_spec, values, path) -> list:
    """What an optomechanical_coupling with a typed_resonance needs and refuses."""
    known = {f'{physics_spec.name}.{feature.name}' for feature in enabled(physics_spec, TYPED_LIGHT_FEATURE)}
    texts = []
    if values['typed_resonance'] not in known:
        texts.append(f"typed_resonance must name an enabled {TYPED_LIGHT_FEATURE} of '{physics_spec.name}' (there: "
                     f"{', '.join(sorted(known)) or 'none, add one'})")
    if values['optical_physics']:
        texts.append('has both optical_physics and typed_resonance: which light is meant? Leave one empty')
    if values['scattering'] != 'forward':
        texts.append('typed light only shifts (scattering forward): how it is turned around the axis follows from the '
                     'solved field. Use a light model (em_fdfd_bor)')
    if values['optical_mode'] != 1:
        texts.append(f"a typed resonance is a single one: set optical_mode to 1 (now {values['optical_mode']})")
    if values['optical_normalisation'] == 'open':
        texts.append('typed light has no open-cavity form: set optical_normalisation to automatic')
    if vctx.study_type in OPTOMECHANICAL_STUDIES and vctx.study_type != OPTOMECHANICS_STUDY:
        texts.append(f'{vctx.study_type} drives the light by a cavity_drive on its light model, which typed light has '
                     f'not: use an {OPTOMECHANICS_STUDY} study, or a light model')
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    parts = [feature.name for feature in enabled(physics_spec, CORNER_FEATURE, FILLED_FEATURE)]
    if parts or settings.get('hole_filling') == AUTOMATIC:
        texts.append('typed light does not know its field beside the faces, so it does not go with helium in inner '
                     f"corners or in holes ({', '.join(parts) or 'hole_filling automatic'}): use a light model, or leave them out")
    if vctx.study_type not in (TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY) and any(     # there shift_per_displacement
            coupling.enabled and coupling.type == MOTION_COUPLING and coupling.target == physics_spec.name
            for coupling in vctx.spec.couplings):
        texts.append(f'typed light does not know how a vibrating solid moves it ({MOTION_COUPLING}): use a light model')
    issues = [Issue('error', path, text) for text in texts]
    order = settings.get('azimuthal_order', 0)
    if physics_spec.type == AXISYMMETRIC_TYPE_NAME and order not in (0, '0', None):
        issues.append(Issue('warning', path, f'film waves of azimuthal order {order} do not shift light that is even '
                                             'around the axis, as typed light is taken (g0 is exactly 0): use '
                                             'azimuthal_order 0'))
    return issues


FEATURES = (FeatureType(
    TYPED_LIGHT_FEATURE, 'Typed light resonance', 'domain_condition', None,
    params=(
        Param('optical_frequency', 'float', 1.934e14, label='Frequency of the light', unit='Hz', min=0.0,
              min_exclusive=True, help='Of the resonance, c / vacuum wavelength (1.934e14 Hz: 1550 nm).',
              tip='Speed of light / wavelength.\n\n1.934e14 Hz is a wavelength of 1550 nm.'),
        Param('shift_per_thickness', 'float', None, label='Shift per film thickness', unit='Hz/m', optional=True,
              help='Change of the optical frequency when the whole film gets thicker by the same amount, below 0: '
                   'uniform_g_om / (2 pi) of an optomechanical_coupling table (with optical_normalisation closed '
                   'both agree exactly), or measured. 1 GHz per nm is 1e18 Hz/m; '
                   'micro-disks and spheres have about -1e18 to -1e19. In a 1D model that of the whole strip. Needed.',
              tip='How far a thicker film moves the resonance; negative, because helium lowers it.\n\nTypical: -3e18 '
                  'Hz/m (3 GHz per nm).'),
        Param('linewidth', 'float', None, label='Linewidth of the light', unit='Hz', min=0.0,
              min_exclusive=True, optional=True,
              help='Full width kappa / (2 pi) of the resonance, all losses and ports together (frequency / Q). Needed.',
              tip='Full width at half maximum of the resonance: frequency / quality factor.'),
        Param('light_profile', 'float', 1.0, label='Pattern of the light on the film', unit='1', min=0.0,
              field_dependent=True,
              help='Relative |E|^2 on the film, an expression of x, y (axisymmetric: r, z of the drawing as x, y; 3D: '
                   'x, y, z) and the parameters, >= 0; only its shape counts. 1: even light.',
              tip='A formula for where on the film the light is strong; only the shape matters.\n\nExample: '
                  'exp(-((x - r0)/w)**2). 1: the same everywhere.'),
        Param('width_across', 'float', None, label='Width of the strip', unit='m', min=0.0,
              min_exclusive=True, optional=True,
              help='1D models only, needed there: size of the strip across the line. The waves are even across it; '
                   'their mass, so also g0 and the zero-point motion of the coupling table, is that of the strip.',
              tip='1D models only: how wide the strip is that the line stands for.')),
    summary="A light resonance given by its numbers instead of a light model: name it in 'Typed resonance' of an "
            "'Optomechanical coupling' of the film.",
    description=(
        f'Stands for a solved light model in an {COUPLING_FEATURE} of the same film (its typed_resonance), in '
        f'{OPTOMECHANICS_STUDY} studies of every film type; an {EIGENFREQUENCY_STUDY} study needs no coupling, its '
        'result light_coupling says how strongly this light sees each wave. An even change of the thickness '
        'shifts the resonance by shift_per_thickness, a wave eta by 2 pi shift_per_thickness int '
        'light_profile eta dA / int light_profile dA, so with the numbers of a light model g0 is the same. Nothing is '
        'solved for the light. Taken as light that is '
        'even around the axis of an axisymmetric film. Not with quantum_noise (no cavity_drive), scattering '
        'counter_propagating, optical_deformation, or helium in inner corners or holes: these need the solved field. A '
        'vibrating solid moves this light by shift_per_displacement of solid_superfluid_motion (a film seen from '
        f'above, {EIGENFREQUENCY_STUDY} and {TIME_DEPENDENT_STUDY} studies).'),
    apply=_apply, validate=_validate, grids=FILM_GRIDS),)
