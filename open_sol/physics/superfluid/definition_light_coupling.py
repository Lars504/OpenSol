"""Topic 'light and waves' of the superfluid film types: the result light_coupling, which an eigenfrequency study gives
by itself when the model has light (light_coupling.py)."""
from ...model.definition_helpers import enabled_feature_entities
from ...model.schema import EIGENFREQUENCY_STUDY, OPTOMECHANICS_STUDY, FeatureType, Issue
from ..mechanics.definition_common import half_drawing_issues
from .definition_common import (AXISYMMETRIC_TYPE_NAME, COUPLING_FEATURE, FILM_FEATURE, MOTION_COUPLING,
                                SURFACE_TYPE_NAME, enabled)
from .definition_optomechanics import OPTICAL_PARTNER, _optical_spec, library_permittivity
from .definition_typed_light import TYPED_LIGHT_FEATURE
from .light_coupling import COLUMNS, HEAT_COLUMNS, REASON, SHIFT_COLUMN
from .optomechanics import COUNTER_PROPAGATING, RATE_COLUMN, SEEN, TURNED_COLUMNS

LIGHT_COUPLING = 'light_coupling'


def _optical_names(spec, physics_spec) -> list:
    """The optical physics whose light touches this film."""
    partner = OPTICAL_PARTNER.get(physics_spec.type)
    return [physics.name for physics in spec.physics if partner and physics.type == partner]


def sees_light(spec, physics_spec) -> bool:
    """The study finds the waves of this film, and the model has light for it."""
    return (spec.study.type == EIGENFREQUENCY_STUDY and spec.study.solves(physics_spec.name)
            and bool(enabled(physics_spec, TYPED_LIGHT_FEATURE) or _optical_names(spec, physics_spec)))


def set_up(ctx, solver, physics_spec, values) -> None:
    if not sees_light(ctx.spec, physics_spec):
        return
    from ...core.mirror import mirror_faces
    from ..mechanics.definition_optomechanics import _crystal_regions
    from ..mechanics.optomechanics import OptomechanicalCoupling
    from .light_coupling import LightCoupling
    names = _optical_names(ctx.spec, physics_spec)
    vibrates = any(coupling.enabled and coupling.type == MOTION_COUPLING and coupling.target == physics_spec.name
                   for coupling in ctx.spec.couplings)
    whole = float(2 ** len(mirror_faces(ctx.spec)))
    crystals = _crystal_regions(ctx) if vibrates and names and physics_spec.type == SURFACE_TYPE_NAME else ()

    def solid_coupling(optical, number, scattering):       # the defaults of the feature of a solid
        return OptomechanicalCoupling(optical, optical, number, 1.0, scattering=scattering, crystal_regions=crystals,
                                      mirror_factor=whole)
    solver.light_coupling = LightCoupling(solver, lambda: ctx.sim.physics, names, library_permittivity(),
                                          solid_coupling)


def _result(session, solver, runtime, feature_spec, options) -> dict:
    if solver.eigen_solve is None:
        from ...core.solver_base import ResultNotSolved
        raise ResultNotSolved(f'{LIGHT_COUPLING}: not solved yet')
    return solver.light_coupling.table()


AUTOMATIC_RESULTS = (FeatureType(
    LIGHT_COUPLING, 'Light and waves', 'monitor', None, result_kind='table', result=_result, listed=sees_light,
    summary='How strongly light sees each wave of the film, and why not where it does not.',
    description=(
        f'In an {EIGENFREQUENCY_STUDY} study with light for the film in the model: a {TYPED_LIGHT_FEATURE}, or an '
        'em_fdfd_bor (axisymmetric film) or em_fdfd_3d physics (film in 3D) that the study solves too. No feature is '
        f"needed. Result 'table', one row per wave and light: {', '.join(name for name, _ in COLUMNS)}, .., "
        f'{REASON[0]}. seen_by_light: {", ".join(SEEN)}; hardly is below 1 % of the shift by an even film as thick as '
        'the crest of the wave; reason says why: the order around the axis does not fit, thicker and thinner places '
        f'cancel, the film hardly moves where the light is. {SHIFT_COLUMN}: shift of the light [Hz] while the wave is '
        '1 nm high at its largest place, below 0 where a thicker film lowers the frequency; a wave that runs around '
        'counts with its size, so the two waves of a pair that vortices split have about the same number. g0: the same '
        f'at the zero-point motion. {RATE_COLUMN} instead of both under light that waves turn around (order 2 M for '
        f'light of order M). g0_film, g0_solid (under such light {" and ".join(name for name, _ in TURNED_COLUMNS)}) '
        'on a vibrating solid (solid_superfluid_motion): typed light needs shift_per_displacement of that coupling for '
        'the solid, else g0 is nan; a solved light gives both. '
        f"{', '.join(name for name, _ in HEAT_COLUMNS)} with light_heating (see there): the force of the heat over "
        f'that of the light. An {COUPLING_FEATURE} of the film gives this table its settings (resonance, scattering, '
        'permittivities), but for the reference point; without one the resonance nearest the wavelength setting is '
        f'taken, or under waves of order m >= 1 the first one of order m / 2 ({COUNTER_PROPAGATING}). The numbers are '
        f'those of an {OPTOMECHANICS_STUDY} study, whose {COUPLING_FEATURE} table has more of them (linewidth, '
        'cooperativity, errors) and which also bends the film by the light. Only integrals over the film are added, '
        'no solve of the light.')),)


def validate(vctx, physics_spec, values) -> list:
    """What a coupling to a light that no feature names would say, as warnings: nobody asked for its table."""
    if not sees_light(vctx.spec, physics_spec):
        return []
    named = [(feature.params or {}).get('optical_physics') for feature in enabled(physics_spec, COUPLING_FEATURE)]
    path, issues = ('physics', physics_spec.name), []
    coated = [entity for _, entities in enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,))
              for entity in entities]
    for name in _optical_names(vctx.spec, physics_spec):
        if name not in named:
            _, settings, found = _optical_spec(vctx, physics_spec, {'optical_physics': name, 'optical_mode': 1}, path)
            if settings is not None and physics_spec.type == AXISYMMETRIC_TYPE_NAME:
                found = found + half_drawing_issues(vctx, name, settings, coated, path)
            issues += [Issue('warning', path, f'result {LIGHT_COUPLING}: {issue.message}') for issue in found]
    return issues
