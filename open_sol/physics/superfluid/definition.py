"""The physics type 'superfluid_film' (a superfluid film on the plane of a 2D model or the line of a 1D model) and the
registration of every superfluid film type, their templates and self-tests."""
# Only modules called definition are found by the registry: a further film type (definition_axisymmetric,
# definition_3d) is imported and registered in `register` below.
from ...core.constants import TRIANGLE_MESH
from ...model.definition_helpers import element_order, on_triangles
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, Issue, Param, PhysicsType,
                             feature_path)
from .definition_3d import SURFACE_FILM
from .definition_axisymmetric import AXISYMMETRIC_FILM
from .definition_common import (COMMON_SETTINGS, FILM_GRIDS, FILM_SEARCHES, FILM_TYPE_NAME, LOAD_FEATURES,
                                MATERIAL_PROPERTIES, PROFILE_FEATURE, RESULT_FEATURES, SOLVER_ROLES, empty_regions,
                                factor_size_issues, film_feature, film_validation, held_edge_feature,
                                on_vibrating_solid, scalar_names, scalars_help, solver_settings)
from .definition_estimates import memory_estimate, time_estimate
from .definition_goals import VORTEX_GOALS
from .definition_topics import (AUTOMATIC_RESULTS, set_up_topics, topic_features, topic_issues, topic_scalars,
                                topic_settings, topic_slots, topic_studies)
from .definition_wall_in_time import SOLID_MOTION
from .renderer import STATE_FIELD_NAMES, film_field_infos
from .selftests import TEMPLATES
from .selftests_surface import SURFACE_TEMPLATES
from .solver import ALPHA_ARRAY
from .solver_flat import OUT_OF_PLANE, UP_DIRECTIONS

_UP_DIRECTION = Param(
    'up_direction', 'choice', OUT_OF_PLANE, label='Up direction', choices=UP_DIRECTIONS,
    choice_labels=((OUT_OF_PLANE, 'Out of the drawing (horizontal surface)'), ('x', 'x (a wall)'), ('y', 'y (a wall)')),
    help='Direction gravity points against. out_of_plane: the drawn surface is horizontal and all of it at one height. x / '
         'y: the drawing is a vertical wall, the film gets thinner upwards (y: 2D models only).',
    tip='Which way is up. It matters for a film above a bath and over heights of millimetres.')
_ENDS_AT_EDGE = Param(
    'film_ends_at_edge', 'bool', False, label='Film ends at its outer edge',
    help='Changes no number. The results of vortices on a plane take the outer edge of the drawn film as a wall and carry a '
         'note about it: a film that goes on around the rim (a coated disk on a post) lets them drift far more slowly. '
         'true: the film really ends there, or the disk is drawn with the radius (disk radius)^2 / (post radius), '
         'which gives the vortices on top the right energy, speed and paths (thin disk, even film; waves need the real '
         'size): no note.',
    tip='Switch it on when the helium really ends at the edge you drew. It only removes a note from the results of '
        'vortices.\n\nOn a coated disk that stands on a post the film goes on around the rim, and vortices drift '
        'far more slowly than on this plane.')
FEATURES = (
    film_feature(
        summary='Says which objects of the drawing carry the helium film.',
        description='The film lies on the selected objects (planar triangles; cells of a 1D model): the drawing shows the '
                    'coated surface from above, the material of an object is the solid under the film. Touching objects '
                    'share one film; its thickness steps smoothly where the solid changes. Where the film ends no helium '
                    'crosses. Vacuum, air or helium_4 painted on a coated object does not cut the film (the run warns): '
                    'cut a hole out with a difference object, or leave the object out of the selection.'),
    held_edge_feature(allow_interior=True), *LOAD_FEATURES, *RESULT_FEATURES, PROFILE_FEATURE,
    *topic_features(FILM_TYPE_NAME), SOLID_MOTION)


def _create(ctx, physics_spec, values):
    """PlanarFilmPhysics on triangles, LineFilmPhysics in a 1D model."""
    from .solver_flat import LineFilmPhysics, PlanarFilmPhysics
    family = PlanarFilmPhysics if ctx.domain.grid_kind == TRIANGLE_MESH else LineFilmPhysics
    solver = family(ctx.domain, up_direction=values['up_direction'], empty=empty_regions(ctx),
                    beside_solid=on_vibrating_solid(ctx, physics_spec),
                    **solver_settings(ctx, physics_spec, values))
    solver.film_ends_at_edge = values['film_ends_at_edge']
    return set_up_topics(ctx, solver, physics_spec, values)


def _validate(vctx, physics_spec, values):
    path = ('physics', physics_spec.name)
    one_d = vctx.spec.dimensions == 1
    if not one_d and not on_triangles(vctx, physics_spec):
        return [Issue('error', path, 'a 2D superfluid film runs on a triangle mesh (MeshSpec kind triangles); rectangular '
                                     'cells serve 1D models only')]
    issues = film_validation(vctx, physics_spec, values) + factor_size_issues(vctx, physics_spec, values, path)
    if one_d and values['up_direction'] == 'y':
        issues.append(Issue('error', path, "a 1D model has no y direction: set up_direction to 'out_of_plane' or 'x'"))
    if not one_d:
        issues += [Issue('error', feature_path(physics_spec, feature),
                         'a film on a plane has no single line to plot along: use a line plot of the film_thickness or '
                         'film_eta fields')
                   for feature in physics_spec.features if feature.enabled and feature.type == PROFILE_FEATURE.name]
    return issues + topic_issues(vctx, physics_spec, values)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    if mesh_kind == TRIANGLE_MESH:
        return (f'Finite elements on triangles ({order}) for the film thickness and the velocity potential on the coated '
                'objects. Curved outlines are followed exactly with quadratic elements. One Newton solve for the film at '
                'rest, then one sparse factorisation for all resonances or one per frequency.', [])
    if spec.dimensions == 1:
        return (f'Line elements ({order}) on the cells of the 1D model: a film that does not vary across the line.', [])
    return ('Rectangular cells are not supported for a 2D film.',
            ['A 2D superfluid film needs a triangle mesh: change the mesh kind to triangles.'])


_FIELDS = film_field_infos(('x', 'y'))
SUPERFLUID_FILM = PhysicsType(
    name=FILM_TYPE_NAME,
    label='Superfluid film',
    default_instance_name='film',
    description='A thin film of superfluid helium-4 on a flat solid surface: on the drawing plane (triangles) or a line (1D, '
                'per metre across). Thickness h at rest from -alpha / h^3 + V - (sigma / rho) lap h = mu_0 (van der Waals '
                'attraction, height, pressure, surface tension) at a given mean thickness, volume, bath height, gas '
                'pressure or dose of gas let into the cell; third-sound waves about it from rho eta_t = -div(rho_s h grad '
                'phi), phi_t = -(3 alpha / h^4) eta + (sigma / rho) lap eta, solved as one real symmetric system in '
                '(phi, eta): resonances with their effective mass and zero-point thickness, or the response to an '
                'oscillating pressure. Film edges let no helium through and leave the surface free. The normal fluid '
                'stands still. The waves keep their temperature unless a film_temperature feature is added '
                '(evaporation, heat into the solid). Vortices, persistent currents around holes and their effect on '
                'the waves come with the vortex features (triangles). A time_dependent study solves the full film, '
                'waves of any height included (steep fronts, solitary waves), and keeps its energy and volume; '
                'mode_nonlinearity gives the frequency shift with the height. Not modelled: the loss of '
                'superfluidity in films of a few atomic layers, dry spots (a film that ruptures ends the run).',
    summary='A superfluid helium film a few nanometres thick on a flat surface: its thickness, and its waves (third sound) '
            'with their frequencies, effective masses and response to a pressure. Use a triangle mesh, or a 1D model '
            'for a strip.',
    group='fluid',
    settings=(_UP_DIRECTION, *COMMON_SETTINGS, _ENDS_AT_EDGE, *topic_settings(FILM_TYPE_NAME)),
    features=FEATURES,
    automatic_results=AUTOMATIC_RESULTS,
    material_properties=MATERIAL_PROPERTIES,
    material_schema={ALPHA_ARRAY: 0.0},
    state_fields=tuple(_FIELDS[name] for name in STATE_FIELD_NAMES),
    output_fields=tuple(_FIELDS.values()),
    source_slots=topic_slots(),
    eigen_searches=FILM_SEARCHES,
    supported_studies=(EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY,
                       *topic_studies(FILM_TYPE_NAME)),
    default_study={'type': EIGENFREQUENCY_STUDY},
    create=_create,
    validate=_validate,
    steps_in_time=lambda settings_values: True,
    fixed_time_step='its step follows the fastest waves of the film',
    memory_estimate=memory_estimate,
    time_estimate=time_estimate,
    scalar_outputs=lambda settings_values, physics_spec: scalar_names(topic_scalars(FILM_TYPE_NAME), settings_values),
    scalar_outputs_help=scalars_help(topic_scalars(FILM_TYPE_NAME)),
    dimensions=(1, 2),
    spaces_2d=('planar',),
    solver_roles=SOLVER_ROLES,
    backends=('gpu', 'cpu'),               # host solves either way; the element fields on the Domain's backend
    grids=FILM_GRIDS,
    resonance_window_grids=FILM_GRIDS,
    mesh_method=_mesh_method,
)


def _selftest_cases():
    from .selftests import SUPERFLUID_FILM_CASES
    from .selftests_auto_filling import AUTO_FILLING_CASES
    from .selftests_cell import CELL_CASES
    from .selftests_corners import CORNER_CASES
    from .selftests_corners_coupled import COUPLED_CORNER_CASES
    from .selftests_dose import DOSE_CASES
    from .selftests_film_skin import FILM_SKIN_CASES
    from .selftests_filled import FILLED_CASES
    from .selftests_filling import FILLING_CASES
    from .selftests_light_heating import LIGHT_HEATING_CASES
    from .selftests_nonlinear import NONLINEAR_FILM_CASES
    from .selftests_optomechanics import SUPERFLUID_LIGHT_CASES
    from .selftests_pinning import PINNING_CASES
    from .selftests_surface import SURFACE_FILM_CASES
    from .selftests_thermal import THERMAL_FILM_CASES
    from .selftests_traps import TRAP_CASES
    from .selftests_view import VIEW_CASES
    from .selftests_volume import SUPERFLUID_VOLUME_CASES
    from .selftests_vortex_charts import CHART_FLOW_CASES
    from .selftests_vortices import VORTEX_CASES
    from .selftests_vortices_3d import SURFACE_VORTEX_CASES
    from .selftests_vortices_outline import OUTLINE_VORTEX_CASES
    return (SUPERFLUID_FILM_CASES + SURFACE_FILM_CASES + THERMAL_FILM_CASES + VORTEX_CASES
            + PINNING_CASES + SUPERFLUID_LIGHT_CASES + LIGHT_HEATING_CASES + NONLINEAR_FILM_CASES
            + SUPERFLUID_VOLUME_CASES + FILLING_CASES + FILLED_CASES + AUTO_FILLING_CASES + CELL_CASES
            + DOSE_CASES + CORNER_CASES + COUPLED_CORNER_CASES + VIEW_CASES + TRAP_CASES + SURFACE_VORTEX_CASES
            + OUTLINE_VORTEX_CASES + CHART_FLOW_CASES + FILM_SKIN_CASES)


def register(registry):
    """Every superfluid film type, their templates and goals, then the self-test loader."""
    for physics_type in (SUPERFLUID_FILM, AXISYMMETRIC_FILM, SURFACE_FILM):
        registry.register_physics(physics_type)
    for key, label, description, factory, summary in TEMPLATES + SURFACE_TEMPLATES:
        registry.register_template(key, label, description, factory, summary=summary)
    registry.register_goals(VORTEX_GOALS)
    registry.register_selftests(_selftest_cases)
